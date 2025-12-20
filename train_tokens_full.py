"""Full fine-tuning with new Mongolian tokens using LoRA"""
import torch
import pandas as pd
from pathlib import Path
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
import logging
import argparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_data(max_samples=20000):
    df = pd.read_csv("data/eduge.csv.gz", compression='gzip')
    df.columns = [c.strip() for c in df.columns]
    
    data = []
    prompts = {
        "спорт": "Спортын мэдээ:",
        "улс төр": "Улс төрийн мэдээ:",
        "эдийн засаг": "Эдийн засгийн мэдээ:",
        "хууль": "Хуулийн мэдээ:",
        "урлаг соёл": "Соёлын мэдээ:",
    }
    
    for idx, row in df.iterrows():
        if idx >= max_samples:
            break
        text = str(row.get('news', '')).strip()
        cat = str(row.get('label', '')).strip()
        
        if not text or text == 'nan' or len(text) < 100:
            continue
        if len(text) > 1500:
            text = text[:1500]
        
        prompt = prompts.get(cat, "Мэдээ:")
        data.append({"instruction": prompt, "output": text})
    
    logger.info(f"Loaded {len(data)} samples")
    return Dataset.from_list(data)

def format_prompt(example, tokenizer, model_type):
    if model_type == "qwen":
        text = f"<|im_start|>system\nТа Монгол хэлний AI туслах.<|im_end|>\n<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n{example['output']}<|im_end|>"
    elif model_type == "mistral":
        text = f"<s>[INST] {example['instruction']} [/INST] {example['output']}</s>"
    elif model_type == "gemma":
        text = f"<start_of_turn>user\n{example['instruction']}<end_of_turn>\n<start_of_turn>model\n{example['output']}<end_of_turn>"
    else:
        text = f"{example['instruction']}\n{example['output']}"
    return {"text": text}

def train(model_name, model_path, base_model, model_type):
    output = f"{model_path}-tokens-v2"
    
    logger.info(f"\n{'='*60}")
    logger.info(f"  FULL TRAINING: {model_name}")
    logger.info(f"{'='*60}")
    
    # Load tokenizer WITH new Mongolian tokens
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    logger.info(f"Vocab size: {len(tokenizer)}")
    
    # Load base model
    logger.info(f"Loading {base_model}...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # Resize for new tokens
    model.resize_token_embeddings(len(tokenizer))
    logger.info("Resized embeddings")
    
    # LoRA config - train ALL important layers
    if "gemma" in base_model.lower():
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    elif "mistral" in base_model.lower():
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    else:  # qwen
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    
    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    
    model = get_peft_model(model, lora_config)
    
    # Also make embeddings trainable
    if hasattr(model.base_model.model, 'model'):
        if hasattr(model.base_model.model.model, 'embed_tokens'):
            model.base_model.model.model.embed_tokens.weight.requires_grad = True
    
    model.print_trainable_parameters()
    
    # Load and format dataset
    dataset = load_data(20000)
    dataset = dataset.map(
        lambda x: format_prompt(x, tokenizer, model_type),
        remove_columns=dataset.column_names
    )
    
    # Training args
    args = TrainingArguments(
        output_dir=output,
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        bf16=True,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    
    # Trainer
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=1024,
        packing=False,
    )
    
    logger.info("Starting training...")
    trainer.train()
    
    # Save
    trainer.save_model(output)
    tokenizer.save_pretrained(output)
    
    logger.info(f"✓ Saved to: {output}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen3b", "qwen7b", "mistral", "gemma", "all"], required=True)
    args = parser.parse_args()
    
    # Use tokenized model paths (with new vocab)
    models = {
        "qwen3b": ("Qwen-3B", "./mongolian-qwen-3b-finetuned", "Qwen/Qwen2.5-3B-Instruct", "qwen"),
        "qwen7b": ("Qwen-7B", "./mongolian-qwen-7b-finetuned", "Qwen/Qwen2.5-7B-Instruct", "qwen"),
        "mistral": ("Mistral-7B", "./mongolian-mistral-finetuned", "mistralai/Mistral-7B-Instruct-v0.2", "mistral"),
        "gemma": ("Gemma2-9B", "./mongolian-gemma2-finetuned", "google/gemma-2-9b-it", "gemma"),
    }
    
    if args.model == "all":
        for key, (name, path, base, mtype) in models.items():
            if Path(path).exists():
                try:
                    train(name, path, base, mtype)
                except Exception as e:
                    logger.error(f"Error {name}: {e}")
                torch.cuda.empty_cache()
    else:
        name, path, base, mtype = models[args.model]
        train(name, path, base, mtype)

if __name__ == "__main__":
    main()
