"""Resume Qwen 3B training from checkpoint"""
import json
import logging
import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import PeftModel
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
        if len(text) > 2000: text = text[:2000] + "..."
        training_data.append({"instruction": prompts.get(cat, "Мэдээ бичнэ үү:"), "input": "", "output": text})
        training_data.append({"instruction": f"Энэ {cat} мэдээний талаар юу хэлж болох вэ?", "input": "", "output": text[:1000]})
    return Dataset.from_list(training_data).train_test_split(test_size=0.05, seed=42)

def format_prompt(ex, tok):
    msgs = [{"role": "system", "content": "Та Монгол хэлний мэдээний AI туслах байна."}]
    msgs.append({"role": "user", "content": ex['instruction']})
    msgs.append({"role": "assistant", "content": ex['output']})
    return {"text": tok.apply_chat_template(msgs, tokenize=False)}

def main():
    checkpoint = "./mongolian-qwen-3b-finetuned/checkpoint-500"
    output_dir = "./mongolian-qwen-3b-finetuned"
    base_model = "Qwen/Qwen2.5-3B-Instruct"
    
    logger.info("="*50)
    logger.info("RESUMING FROM CHECKPOINT-500")
    logger.info("="*50)
    
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
