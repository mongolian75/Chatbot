"""
Evaluate all trained Mongolian models with detailed Q&A output
"""
import json
import logging
import time
import torch
from pathlib import Path
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import pandas as pd
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import nltk
try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt', quiet=True)

MODELS = {
    "Qwen-3B": {
        "path": "./mongolian-qwen-3b-finetuned",
        "base": "Qwen/Qwen2.5-3B-Instruct",
        "type": "qwen"
    },
    "Qwen-7B": {
        "path": "./mongolian-qwen-7b-finetuned",
        "base": "Qwen/Qwen2.5-7B-Instruct",
        "type": "qwen"
    },
    "ChatGLM3": {
        "path": "./mongolian-chatglm3-finetuned",
        "base": "THUDM/chatglm3-6b",
        "type": "chatglm"
    },
    "Mistral-7B": {
        "path": "./mongolian-mistral-finetuned",
        "base": "mistralai/Mistral-7B-Instruct-v0.2",
        "type": "mistral"
    },
}

def load_qa_data(filepath="mongol_100_qa.json"):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def calculate_bleu(reference, candidate):
    if not candidate or len(candidate) < 2:
        return 0, 0, 0, 0
    
    smoothie = SmoothingFunction().method1
    ref_tokens = list(reference)
    cand_tokens = list(candidate)
    ref_words = reference.split()
    cand_words = candidate.split()
    
    try:
        bleu1_char = sentence_bleu([ref_tokens], cand_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        bleu1_word = sentence_bleu([ref_words], cand_words, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        bleu2_word = sentence_bleu([ref_words], cand_words, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
        bleu4_word = sentence_bleu([ref_words], cand_words, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        return bleu1_char, bleu1_word, bleu2_word, bleu4_word
    except:
        return 0, 0, 0, 0

def generate_response(model, tokenizer, question, model_type, max_tokens=200):
    try:
        if model_type == "qwen":
            messages = [
                {"role": "system", "content": "Та Монгол хэлний AI туслах байна."},
                {"role": "user", "content": question}
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        elif model_type == "mistral":
            text = f"<s>[INST] {question} [/INST]"
        elif model_type == "chatglm":
            text = f"<|user|>\n{question}\n<|assistant|>\n"
        else:
            text = question
        
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        
        start = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.time() - start
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response.strip(), elapsed
    except Exception as e:
        logger.error(f"Generation error: {e}")
        return "", 0

def evaluate_model(model_name, model_info, qa_data):
    path = model_info["path"]
    base = model_info["base"]
    model_type = model_info["type"]
    
    if not Path(path).exists():
        logger.warning(f"Model not found: {path}")
        return None
    
    logger.info(f"Loading {model_name} from {path}...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            base,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        model = PeftModel.from_pretrained(model, path)
        model.eval()
    except Exception as e:
        logger.error(f"Failed to load {model_name}: {e}")
        return None
    
    results = []
    print(f"\n{'='*80}")
    print(f"  EVALUATING: {model_name}")
    print(f"{'='*80}\n")
    
    for i, qa in enumerate(qa_data):
        question = qa["question"]
        expected = qa["answer"]
        
        response, elapsed = generate_response(model, tokenizer, question, model_type)
        bleu1_c, bleu1_w, bleu2_w, bleu4_w = calculate_bleu(expected, response)
        
        print(f"Q{i+1}: {question}")
        print(f"  Expected: {expected}")
        print(f"  Model:    {response[:150]}{'...' if len(response) > 150 else ''}")
        print(f"  BLEU-1: {bleu1_w:.4f} | Time: {elapsed:.2f}s")
        print()
        
        results.append({
            "id": i + 1,
            "question": question,
            "expected": expected,
            "response": response,
            "bleu1_char": bleu1_c,
            "bleu1_word": bleu1_w,
            "bleu2_word": bleu2_w,
            "bleu4_word": bleu4_w,
            "time": elapsed
        })
        
        if (i + 1) % 20 == 0:
            logger.info(f"Progress: {i+1}/{len(qa_data)}")
    
    # Clear GPU
    del model
    torch.cuda.empty_cache()
    
    return {
        "model": model_name,
        "results": results,
        "avg_bleu1_char": sum(r["bleu1_char"] for r in results) / len(results),
        "avg_bleu1_word": sum(r["bleu1_word"] for r in results) / len(results),
        "avg_bleu2_word": sum(r["bleu2_word"] for r in results) / len(results),
        "avg_bleu4_word": sum(r["bleu4_word"] for r in results) / len(results),
        "avg_time": sum(r["time"] for r in results) / len(results),
    }

def main():
    print("="*80)
    print("  MONGOLIAN MODEL EVALUATION")
    print("="*80)
    
    qa_data = load_qa_data()
    print(f"Loaded {len(qa_data)} questions\n")
    
    all_results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for name, info in MODELS.items():
        if not Path(info["path"]).exists():
            print(f"⚠ Skipping {name} - not found")
            continue
        
        result = evaluate_model(name, info, qa_data)
        if result:
            all_results.append(result)
            
            # Save individual results
            filename = f"eval_{name.replace('-', '_').lower()}_{timestamp}.json"
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"✓ Saved: {filename}")
    
    # Print summary
    print("\n" + "="*80)
    print("  FINAL RESULTS")
    print("="*80)
    print(f"\n{'Model':<12} {'BLEU-1(C)':<12} {'BLEU-1(W)':<12} {'BLEU-2(W)':<12} {'Avg Time':<10}")
    print("-"*60)
    
    for r in all_results:
        print(f"{r['model']:<12} {r['avg_bleu1_char']:<12.4f} {r['avg_bleu1_word']:<12.4f} {r['avg_bleu2_word']:<12.4f} {r['avg_time']:<10.2f}s")
    
    print("-"*60)
    
    if all_results:
        best = max(all_results, key=lambda x: x['avg_bleu1_word'])
        print(f"\n🏆 Best Model: {best['model']} (BLEU-1 Word: {best['avg_bleu1_word']:.4f})")
    
    # Save summary CSV
    csv_file = f"evaluation_summary_{timestamp}.csv"
    rows = []
    for r in all_results:
        for d in r["results"]:
            rows.append({
                "Model": r["model"],
                "Q_ID": d["id"],
                "Question": d["question"],
                "Expected": d["expected"],
                "Response": d["response"],
                "BLEU1_Word": d["bleu1_word"],
                "Time": d["time"]
            })
    
    df = pd.DataFrame(rows)
    df.to_csv(csv_file, index=False, encoding='utf-8-sig')
    print(f"\n✓ Detailed CSV: {csv_file}")

if __name__ == "__main__":
    main()
