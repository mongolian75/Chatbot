import os
import json
import logging
from pathlib import Path
import torch
from dataclasses import dataclass
import pandas as pd
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, PeftModel
from trl import SFTTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_eduge_dataset(max_samples=30000):
    filepath = "data/eduge.csv.gz"
    df = pd.read_csv(filepath, compression='gzip')
    df.columns = [c.strip() for c in df.columns]
    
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

def main():
    checkpoint_path = "./mongolian-qwen-7b-finetuned/checkpoint-4500"
    output_dir = "./mongolian-qwen-7b-finetuned"
    base_model = "Qwen/Qwen2.5-7B-Instruct"
    
    logger.info("="*60)
    logger.info("  RESUMING TRAINING FROM CHECKPOINT")
    logger.info("="*60)
    logger.info(f"Checkpoint: {checkpoint_path}")
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Load dataset
    logger.info("Loading dataset...")
    dataset = load_eduge_dataset(30000)
    train_dataset = dataset['train'].map(lambda x: format_prompt(x, tokenizer), remove_columns=dataset['train'].column_names)
    val_dataset = dataset['test'].map(lambda x: format_prompt(x, tokenizer), remove_columns=dataset['test'].column_names)
    
    # Load model from checkpoint
    logger.info("Loading model from checkpoint...")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Training args
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=50,
        save_steps=500,
        eval_steps=500,
        eval_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True,
        fp16=True,
        optim="adamw_torch",
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    
    # Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=1024,
        packing=False,
    )
    
    # Resume from checkpoint
    logger.info("Resuming training...")
    trainer.train(resume_from_checkpoint=checkpoint_path)
    
    # Save final model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    with open(f"{output_dir}/training_config.json", "w") as f:
        json.dump({"base_model": base_model, "max_samples": 30000, "num_epochs": 2}, f)
    
    logger.info(f"✓ Training complete! Model saved to: {output_dir}")

if __name__ == "__main__":
    main()
