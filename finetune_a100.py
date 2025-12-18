"""
Usage:
    python finetune_a100.py --train --samples 75000 --epochs 3
    python finetune_a100.py --test ./mongolian-qwen-7b-finetuned
"""

import os
import json
import logging
from pathlib import Path
import torch
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    output_dir: str = "./mongolian-qwen-7b-finetuned"
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    num_epochs: int = 3
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-4
    max_seq_length: int = 1024
    max_samples: int = 75000
    save_steps: int = 500
    logging_steps: int = 50
    warmup_ratio: float = 0.03
    use_4bit: bool = False


def download_dataset():
    import urllib.request
    
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    filepath = data_dir / "eduge.csv.gz"
    if not filepath.exists():
        url = "https://github.com/tugstugi/mongolian-nlp/raw/master/datasets/eduge.csv.gz"
        logger.info(f"Downloading dataset from {url}...")
        urllib.request.urlretrieve(url, filepath)
        logger.info(f"✓ Downloaded to {filepath}")
    else:
        logger.info(f"✓ Dataset exists: {filepath}")
    
    return filepath


def load_eduge_dataset(max_samples: int = 75000):
    """Load and prepare Eduge dataset"""
    import pandas as pd
    from datasets import Dataset
    
    # Download if needed
    download_dataset()
    
    filepath = "data/eduge.csv.gz"
    logger.info(f"Loading Eduge dataset...")
    df = pd.read_csv(filepath, compression='gzip')
    df.columns = [c.strip() for c in df.columns]
    logger.info(f"Total articles: {len(df)}")
    
    training_data = []
    category_prompts = {
        "спорт": "Спортын мэдээ бичнэ үү:",
        "улс төр": "Улс төрийн мэдээ бичнэ үү:",
        "эдийн засаг": "Эдийн засгийн мэдээ бичнэ үү:",
        "хууль": "Хууль эрх зүйн мэдээ бичнэ үү:",
        "урлаг соёл": "Урлаг соёлын мэдээ бичнэ үү:",
        "эрүүл мэнд": "Эрүүл мэндийн мэдээ бичнэ үү:",
        "технологи": "Технологийн мэдээ бичнэ үү:",
        "байгал орчин": "Байгаль орчны мэдээ бичнэ үү:",
        "боловсрол": "Боловсролын мэдээ бичнэ үү:",
    }
    
    for idx, row in df.iterrows():
        if idx >= max_samples:
            break
        text = str(row.get('news', '')).strip()
        category = str(row.get('label', '')).strip()
        if not text or text == 'nan' or len(text) < 100:
            continue
        if len(text) > 2000:
            text = text[:2000] + "..."
        
        prompt = category_prompts.get(category, "Мэдээ бичнэ үү:")
        training_data.append({"instruction": prompt, "input": "", "output": text})
        training_data.append({"instruction": f"Энэ {category} мэдээний талаар юу хэлж болох вэ?", "input": "", "output": text[:1000]})
    
    logger.info(f"Created {len(training_data)} training examples")
    dataset = Dataset.from_list(training_data)
    dataset = dataset.train_test_split(test_size=0.05, seed=42)
    return dataset


def format_prompt(example, tokenizer):
    """Format for Qwen chat template"""
    messages = [{"role": "system", "content": "Та Монгол хэлний мэдээний AI туслах байна."}]
    if example.get("input"):
        messages.append({"role": "user", "content": f"{example['instruction']}\n\n{example['input']}"})
    else:
        messages.append({"role": "user", "content": example['instruction']})
    messages.append({"role": "assistant", "content": example['output']})
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return {"text": text}


def setup_model_and_tokenizer(config: TrainingConfig):
    """Load model with LoRA"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    
    logger.info(f"Loading base model: {config.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def train(config: TrainingConfig):
    """Main training function"""
    from transformers import TrainingArguments
    from trl import SFTTrainer
    
    logger.info("="*60)
    logger.info("  MONGOLIAN QWEN FINE-TUNING (A100)")
    logger.info("="*60)
    logger.info(f"Base model: {config.base_model}")
    logger.info(f"Max samples: {config.max_samples}")
    logger.info(f"Batch size: {config.batch_size} x {config.gradient_accumulation_steps}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB")
    logger.info("="*60)
    
    dataset = load_eduge_dataset(config.max_samples)
    logger.info(f"Train: {len(dataset['train'])}, Val: {len(dataset['test'])}")
    
    model, tokenizer = setup_model_and_tokenizer(config)
    
    train_dataset = dataset['train'].map(lambda x: format_prompt(x, tokenizer), remove_columns=dataset['train'].column_names)
    val_dataset = dataset['test'].map(lambda x: format_prompt(x, tokenizer), remove_columns=dataset['test'].column_names)
    
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=0.01,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.save_steps,
        eval_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True,
        fp16=True,
        optim="adamw_torch",
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=config.max_seq_length,
        packing=False,
    )
    
    logger.info("Starting training...")
    trainer.train()
    
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    
    with open(f"{config.output_dir}/training_config.json", "w") as f:
        json.dump(config.__dict__, f, indent=2)
    
    logger.info(f"✓ Model saved to: {config.output_dir}")


def test_model(model_path: str):
    """Test fine-tuned model"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    
    with open(f"{model_path}/training_config.json") as f:
        config = json.load(f)
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(config['base_model'], torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(model, model_path)
    model.eval()
    
    prompts = ["Спортын мэдээ бичнэ үү:", "Монголын эдийн засгийн байдал ямар байна?", "Улаанбаатар хотын тухай ярина уу."]
    
    print("\n" + "="*60)
    print("  TESTING FINE-TUNED MODEL")
    print("="*60)
    
    for prompt in prompts:
        messages = [{"role": "system", "content": "Та Монгол хэлний AI туслах байна."}, {"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=300, temperature=0.7, do_sample=True, pad_token_id=tokenizer.eos_token_id)
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"\n📝 {prompt}")
        print(f"🤖 {response[:500]}...")
        print("-"*60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune Qwen on Mongolian data")
    parser.add_argument("--train", action="store_true", help="Start training")
    parser.add_argument("--test", type=str, help="Test model from path")
    parser.add_argument("--samples", type=int, default=75000, help="Max samples")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    args = parser.parse_args()
    
    if args.train:
        config = TrainingConfig(max_samples=args.samples, num_epochs=args.epochs)
        train(config)
    elif args.test:
        test_model(args.test)
    else:
        parser.print_help()
