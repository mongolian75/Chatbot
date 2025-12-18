"""Fine-tune Gemma-2-9B on Mongolian Data"""
import os
import json
import logging
import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_dataset(max_samples=25000):
    df = pd.read_csv("data/eduge.csv.gz", compression='gzip')
    df.columns = [c.strip() for c in df.columns]
    training_data = []
    prompts = {"спорт": "Спортын мэдээ бичнэ үү:", "улс төр": "Улс төрийн мэдээ бичнэ үү:", "эдийн засаг": "Эдийн засгийн мэдээ бичнэ үү:", "хууль": "Хууль эрх зүйн мэдээ бичнэ үү:", "урлаг соёл": "Урлаг соёлын мэдээ бичнэ үү:", "эрүүл мэнд": "Эрүүл мэндийн мэдээ бичнэ үү:", "технологи": "Технологийн мэдээ бичнэ үү:", "байгал орчин": "Байгаль орчны мэдээ бичнэ үү:", "боловсрол": "Боловсролын мэдээ бичнэ үү:"}
    for idx, row in df.iterrows():
        if idx >= max_samples: break
        text = str(row.get('news', '')).strip()
        cat = str(row.get('label', '')).strip()
        if not text or text == 'nan' or len(text) < 100: continue
        if len(text) > 2000: text = text[:2000]
        training_data.append({"instruction": prompts.get(cat, "Мэдээ бичнэ үү:"), "output": text})
        training_data.append({"instruction": f"Энэ {cat} мэдээний талаар юу хэлж болох вэ?", "output": text[:1000]})
    logger.info(f"Created {len(training_data)} examples")
    return Dataset.from_list(training_data).train_test_split(test_size=0.05, seed=42)

def format_prompt(ex, tok):
    text = f"<start_of_turn>user\n{ex['instruction']}<end_of_turn>\n<start_of_turn>model\n{ex['output']}<end_of_turn>"
    return {"text": text}

def train():
    output_dir = "./mongolian-gemma2-finetuned"
    base_model = "google/gemma-2-9b-it"
    
    logger.info("="*50)
    logger.info("  GEMMA-2-9B FINE-TUNING")
    logger.info("="*50)
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    dataset = load_dataset(25000)
    logger.info(f"Train: {len(dataset['train'])}, Val: {len(dataset['test'])}")
    
    train_data = dataset['train'].map(lambda x: format_prompt(x, tokenizer), remove_columns=dataset['train'].column_names)
    val_data = dataset['test'].map(lambda x: format_prompt(x, tokenizer), remove_columns=dataset['test'].column_names)
    
    logger.info("Loading Gemma-2-9B...")
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True, attn_implementation="eager")
    
    lora_config = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    args = TrainingArguments(output_dir=output_dir, num_train_epochs=3, per_device_train_batch_size=4, per_device_eval_batch_size=4, gradient_accumulation_steps=4, learning_rate=2e-4, warmup_ratio=0.03, lr_scheduler_type="cosine", logging_steps=50, save_steps=500, eval_steps=500, eval_strategy="steps", save_total_limit=2, fp16=True, optim="adamw_torch", report_to="none", gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_data, eval_dataset=val_data, tokenizer=tokenizer, dataset_text_field="text", max_seq_length=1024, packing=False)
    
    logger.info("Starting Gemma training...")
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    with open(f"{output_dir}/training_config.json", "w") as f:
        json.dump({"base_model": base_model}, f)
    logger.info(f"Gemma saved to {output_dir}")

if __name__ == "__main__":
    train()
