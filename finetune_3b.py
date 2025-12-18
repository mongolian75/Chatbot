"""
Fine-tune Qwen2.5-3B on Mongolian Data
"""

import os
import json
import logging
from pathlib import Path
import torch
from dataclasses import dataclass
import pandas as pd
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    output_dir: str = "./mongolian-qwen-3b-finetuned"
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    num_epochs: int = 3
    batch_size: int = 16
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-4
    max_seq_length: int = 1024
    max_samples: int = 50000
    save_steps: int = 500
    logging_steps: int = 50
    warmup_ratio: float = 0.03

def load_eduge_dataset(max_samples=50000):
    filepath = "data/eduge.csv.gz"
    logger.info("Loading Eduge dataset...")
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
    return dataset.train_test_split(test_size=0.05, seed=42)

def format_prompt(example, tokenizer):
    messages = [{"role": "system", "content": "Та Монгол хэлний мэдээний AI туслах байна."}]
    if example.get("input"):
        messages.append({"role": "user", "content": f"{example['instruction']}\n\n{example['input']}"})
    else:
        messages.append({"role": "user", "content": example['instruction']})
    messages.append({"role": "assistant", "content": example['output']})
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

def train(config: TrainingConfig):
    logger.info("="*60)
    logger.info("  MONGOLIAN QWEN 3B FINE-TUNING")
    logger.info("="*60)
    logger.info(f"Base model: {config.base_model}")
    logger.info(f"Max samples: {config.max_samples}")
    logger.info(f"Batch size: {config.batch_size} x {config.gradient_accumulation_steps}")
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info("="*60)
    
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    dataset = load_eduge_dataset(config.max_samples)
    logger.info(f"Train: {len(dataset['train'])}, Val: {len(dataset['test'])}")
    
    train_dataset = dataset['train'].map(lambda x: format_prompt(x, tokenizer), remove_columns=dataset['train'].column_names)
    val_dataset = dataset['test'].map(lambda x: format_prompt(x, tokenizer), remove_columns=dataset['test'].column_names)
    
    logger.info("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(config.base_model, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
    
    lora_config = LoraConfig(r=config.lora_r, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    training_args = TrainingArguments(output_dir=config.output_dir, num_train_epochs=config.num_epochs, per_device_train_batch_size=config.batch_size, per_device_eval_batch_size=config.batch_size, gradient_accumulation_steps=config.gradient_accumulation_steps, learning_rate=config.learning_rate, weight_decay=0.01, warmup_ratio=config.warmup_ratio, lr_scheduler_type="cosine", logging_steps=config.logging_steps, save_steps=config.save_steps, eval_steps=config.save_steps, eval_strategy="steps", save_total_limit=3, load_best_model_at_end=True, fp16=True, optim="adamw_torch", report_to="none", gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    
    trainer = SFTTrainer(model=model, args=training_args, train_dataset=train_dataset, eval_dataset=val_dataset, tokenizer=tokenizer, dataset_text_field="text", max_seq_length=config.max_seq_length, packing=False)
    
    logger.info("Starting training...")
    trainer.train()
    
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    
    with open(f"{config.output_dir}/training_config.json", "w") as f:
        json.dump(config.__dict__, f, indent=2)
    
    logger.info(f"Model saved to: {config.output_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--samples", type=int, default=50000)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    
    if args.train:
        config = TrainingConfig(max_samples=args.samples, num_epochs=args.epochs)
        train(config)
    else:
        parser.print_help()
