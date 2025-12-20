"""Evaluate models with new Mongolian tokens"""
import json
import time
import torch
from pathlib import Path
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
from datetime import datetime

def load_qa():
    with open("mongol_100_qa.json", 'r', encoding='utf-8') as f:
        return json.load(f)

def calc_bleu(ref, cand):
    if not cand:
        return 0, 0
    smooth = SmoothingFunction().method1
    try:
        b1c = sentence_bleu([list(ref)], list(cand), weights=(1,0,0,0), smoothing_function=smooth)
        b1w = sentence_bleu([ref.split()], cand.split(), weights=(1,0,0,0), smoothing_function=smooth)
        return round(b1c, 4), round(b1w, 4)
    except:
        return 0, 0

def evaluate(name, path):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    
    if not Path(path).exists():
        print("  Not found")
        return None
    
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    
    qa = load_qa()
    results = []
    
    for i, item in enumerate(qa):
        q = item["question"]
        expected = item["answer"]
        
        try:
            messages = [{"role": "user", "content": q}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            
            start = time.time()
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=150, temperature=0.7, do_sample=True, pad_token_id=tokenizer.eos_token_id)
            elapsed = time.time() - start
            
            response = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        except Exception as e:
            response = f"[ERROR: {str(e)[:30]}]"
            elapsed = 0
        
        b1c, b1w = calc_bleu(expected, response)
        
        if i < 5:
            print(f"Q{i+1}: {q}")
            print(f"  Expected: {expected}")
            print(f"  Model: {response[:80]}...")
            print(f"  BLEU: {b1w:.4f}")
        
        results.append({
            "model": name, "q_id": i+1, "question": q,
            "expected": expected, "response": response,
            "bleu1_char": b1c, "bleu1_word": b1w, "time": round(elapsed, 2)
        })
    
    del model
    torch.cuda.empty_cache()
    
    valid = [r for r in results if "[ERROR" not in r["response"]]
    if valid:
        avg_c = sum(r["bleu1_char"] for r in valid) / len(valid)
        avg_w = sum(r["bleu1_word"] for r in valid) / len(valid)
        avg_t = sum(r["time"] for r in valid) / len(valid)
        print(f"\n  Results: {len(valid)}/100 valid")
        print(f"  BLEU-1 Char: {avg_c:.4f}")
        print(f"  BLEU-1 Word: {avg_w:.4f}")
        print(f"  Avg Time: {avg_t:.2f}s")
    
    return results

def main():
    print("="*50)
    print("  EVALUATION - MODELS WITH MONGOLIAN TOKENS")
    print("="*50)
    
    models = [
        ("Qwen-3B-Tokens", "./mongolian-qwen-3b-finetuned-tokens"),
        ("Qwen-7B-Tokens", "./mongolian-qwen-7b-finetuned-tokens"),
        ("Mistral-7B-Tokens", "./mongolian-mistral-finetuned-tokens"),
        ("Gemma2-9B-Tokens", "./mongolian-gemma2-finetuned-tokens"),
    ]
    
    all_results = []
    summaries = []
    
    for name, path in models:
        results = evaluate(name, path)
        if results:
            all_results.extend(results)
            valid = [r for r in results if "[ERROR" not in r["response"]]
            if valid:
                summaries.append({
                    "Model": name,
                    "BLEU1_Char": round(sum(r["bleu1_char"] for r in valid) / len(valid), 4),
                    "BLEU1_Word": round(sum(r["bleu1_word"] for r in valid) / len(valid), 4),
                    "Avg_Time": round(sum(r["time"] for r in valid) / len(valid), 2),
                    "Valid": len(valid)
                })
    
    # Summary
    print("\n" + "="*60)
    print("  FINAL SUMMARY")
    print("="*60)
    print(f"\n{'Model':<20} {'BLEU1(C)':<12} {'BLEU1(W)':<12} {'Time':<10}")
    print("-"*55)
    for s in summaries:
        print(f"{s['Model']:<20} {s['BLEU1_Char']:<12} {s['BLEU1_Word']:<12} {s['Avg_Time']:<10}s")
    
    if summaries:
        best = max(summaries, key=lambda x: x['BLEU1_Word'])
        print(f"\n🏆 Best: {best['Model']} (BLEU-1 Word: {best['BLEU1_Word']})")
    
    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    df = pd.DataFrame(all_results)
    df.to_csv(f"eval_tokens_{ts}.csv", index=False, encoding='utf-8-sig')
    
    df_sum = pd.DataFrame(summaries)
    df_sum.to_csv(f"eval_tokens_summary_{ts}.csv", index=False)
    
    print(f"\n✓ Saved: eval_tokens_{ts}.csv")
    print(f"✓ Saved: eval_tokens_summary_{ts}.csv")

if __name__ == "__main__":
    main()
