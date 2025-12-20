"""
Continue training models to learn new Mongolian token embeddings
"""
import os
import json
import logging
import torch
import pandas as pd
from pathlib import Path
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, PeftModel
from trl import SFTTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_dataset(max_samples=15000):
    """Load Mongolian dataset"""
    df = pd.read_csv("data/eduge.csv.gz", compression='gzip')
    df.columns = [c.strip() for c in df.columns]
    
    training_data = []
    for idx, row in df.iterrows():
        if idx >= max_samples:
            break
        text = str(row.get('news', '')).strip()
        if not text or text == 'nan' or len(text) < 100:
            continue
        if len(text) > 1500:
            text = text[:1500]
        training_data.append({"text": text})
    
    logger.info(f"Loaded {len(training_data)} samples")
    return Dataset.from_list(training_data)

def train_model(model_name, model_path, base_model):
    """Continue training to learn new token embeddings"""
    
    logger.info(f"\n{'='*60}")
    logger.info(f"  Training: {model_name}")
    logger.info(f"{'='*60}")
    
    output_dir = f"{model_path}-with-tokens"
    
    # Load tokenizer (with new tokens)
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    logger.info(f"Vocab size: {len(tokenizer)}")
    
    # Load base model
    logger.info("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # Resize embeddings for new tokens
    model.resize_token_embeddings(len(tokenizer))
    logger.info("✓ Token embeddings resized")
    
    # Load existing LoRA adapter if exists
    if Path(f"{model_path}/adapter_config.json").exists():
        logger.info("Loading existing LoRA adapter...")
        model = PeftModel.from_pretrained(model, model_path)
        model = model.merge_and_unload()
    
    # New LoRA for token learning
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "embed_tokens"]
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load dataset
    dataset = load_dataset(15000)
    
    # Training args
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        warmup_ratio=0.1,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        fp16=True,
        report_to="none",
        gradient_checkpointing=True,
    )
    
    # Trainer
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=512,
    )
    
    logger.info("Starting training...")
    trainer.train()
    
    # Save
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    logger.info(f"✓ Model saved to: {output_dir}")
    return output_dir

def main():
    models = {
        "Qwen-3B": {
            "path": "./mongolian-qwen-3b-finetuned",
            "base": "Qwen/Qwen2.5-3B-Instruct"
        },
        "Qwen-7B": {
            "path": "./mongolian-qwen-7b-finetuned",
            "base": "Qwen/Qwen2.5-7B-Instruct"
        },
        "Mistral-7B": {
            "path": "./mongolian-mistral-finetuned",
            "base": "mistralai/Mistral-7B-Instruct-v0.2"
        },
        "Gemma2-9B": {
            "path": "./mongolian-gemma2-finetuned",
            "base": "google/gemma-2-9b-it"
        },
    }
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen3b", "qwen7b", "mistral", "gemma", "all"], default="all")
    args = parser.parse_args()
    
    model_map = {
        "qwen3b": "Qwen-3B",
        "qwen7b": "Qwen-7B", 
        "mistral": "Mistral-7B",
        "gemma": "Gemma2-9B"
    }
    
    if args.model == "all":
        for name, info in models.items():
            if Path(info["path"]).exists():
                train_model(name, info["path"], info["base"])
                torch.cuda.empty_cache()
    else:
        name = model_map[args.model]
        info = models[name]
        if Path(info["path"]).exists():
            train_model(name, info["path"], info["base"])

if __name__ == "__main__":
    main()
