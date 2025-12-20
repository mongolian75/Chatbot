"""Train models to learn new Mongolian token embeddings"""
import torch
import pandas as pd
from pathlib import Path
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
import logging
import argparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_data(tokenizer, max_samples=8000):
    df = pd.read_csv("data/eduge.csv.gz", compression='gzip')
    df.columns = [c.strip() for c in df.columns]
    texts = []
    for idx, row in df.iterrows():
        if idx >= max_samples:
            break
        text = str(row.get('news', '')).strip()
        if text and text != 'nan' and len(text) > 100:
            if len(text) > 800:
                text = text[:800]
            texts.append(text)
    
    def tokenize(examples):
        return tokenizer(examples["text"], truncation=True, max_length=512, padding="max_length")
    
    dataset = Dataset.from_dict({"text": texts})
    dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])
    return dataset

def train(model_name, model_path, base_model):
    output = f"{model_path}-tokens"
    
    logger.info(f"\n{'='*50}")
    logger.info(f"  Training: {model_name}")
    logger.info(f"{'='*50}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    logger.info(f"Vocab size: {len(tokenizer)}")
    
    # Load in bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        base_model, 
        torch_dtype=torch.bfloat16,
        device_map="auto", 
        trust_remote_code=True
    )
    
    model.resize_token_embeddings(len(tokenizer))
    
    # Freeze all
    for param in model.parameters():
        param.requires_grad = False
    
    # Enable embed_tokens
    if hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
        model.model.embed_tokens.weight.requires_grad = True
    elif hasattr(model, 'transformer') and hasattr(model.transformer, 'wte'):
        model.transformer.wte.weight.requires_grad = True
    
    # Enable lm_head
    if hasattr(model, 'lm_head'):
        model.lm_head.weight.requires_grad = True
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable: {trainable:,} / {total:,}")
    
    dataset = load_data(tokenizer, max_samples=8000)
    logger.info(f"Dataset: {len(dataset)} samples")
    
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    args = TrainingArguments(
        output_dir=output,
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        warmup_ratio=0.1,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        bf16=True,
        fp16=False,
        report_to="none",
        remove_unused_columns=False,
        optim="adamw_torch",
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    
    logger.info("Starting training...")
    trainer.train()
    
    trainer.save_model(output)
    tokenizer.save_pretrained(output)
    logger.info(f"Saved to: {output}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen3b", "qwen7b", "mistral", "gemma", "all"], default="qwen3b")
    args = parser.parse_args()
    
    models = {
        "qwen3b": ("Qwen-3B", "./mongolian-qwen-3b-finetuned", "Qwen/Qwen2.5-3B-Instruct"),
        "qwen7b": ("Qwen-7B", "./mongolian-qwen-7b-finetuned", "Qwen/Qwen2.5-7B-Instruct"),
        "mistral": ("Mistral-7B", "./mongolian-mistral-finetuned", "mistralai/Mistral-7B-Instruct-v0.2"),
        "gemma": ("Gemma2-9B", "./mongolian-gemma2-finetuned", "google/gemma-2-9b-it"),
    }
    
    if args.model == "all":
        for key, (name, path, base) in models.items():
            if Path(path).exists():
                try:
                    train(name, path, base)
                except Exception as e:
                    logger.error(f"Error: {name}: {e}")
                torch.cuda.empty_cache()
    else:
        name, path, base = models[args.model]
        train(name, path, base)

if __name__ == "__main__":
    main()
