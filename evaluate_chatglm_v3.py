"""
ChatGLM3 evaluation - direct inference without generate()
"""
import json
import time
import torch
from pathlib import Path
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import pandas as pd
from datetime import datetime

def load_qa_data(filepath="mongol_100_qa.json"):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def calculate_bleu(reference, candidate):
    if not candidate or "[ERROR" in candidate:
        return 0, 0
    smoothie = SmoothingFunction().method1
    try:
        bleu1_char = sentence_bleu([list(reference)], list(candidate), weights=(1,0,0,0), smoothing_function=smoothie)
        bleu1_word = sentence_bleu([reference.split()], candidate.split(), weights=(1,0,0,0), smoothing_function=smoothie)
        return bleu1_char, bleu1_word
    except:
        return 0, 0

def main():
    print("="*80)
    print("  CHATGLM3 - DIRECT LOADING")
    print("="*80)
    
    qa_data = load_qa_data()
    print(f"Loaded {len(qa_data)} questions\n")
    
    # Load ChatGLM3 directly from checkpoint (merged model)
    checkpoint_path = "./mongolian-chatglm3-finetuned/checkpoint-8892"
    
    print(f"Loading from checkpoint: {checkpoint_path}")
    
    from transformers import AutoTokenizer, AutoModel
    
    # Try loading the base model and use LoRA differently
    base_model = "THUDM/chatglm3-6b"
    
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    
    print("Loading base model...")
    model = AutoModel.from_pretrained(
        base_model,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # Try to load adapter with older method
    print("Loading adapter...")
    from peft import PeftModel, PeftConfig
    
    adapter_path = "./mongolian-chatglm3-finetuned"
    
    try:
        # Get peft config
        peft_config = PeftConfig.from_pretrained(adapter_path)
        print(f"LoRA config loaded: r={peft_config.r}, alpha={peft_config.lora_alpha}")
        
        # Merge adapter
        model = PeftModel.from_pretrained(model, adapter_path)
        print("Merging adapter into base model...")
        model = model.merge_and_unload()
        print("Merge successful!")
        
    except Exception as e:
        print(f"Adapter loading failed: {e}")
        print("Using base model only...")
    
    model.eval()
    
    results = []
    errors = 0
    
    print("\nStarting evaluation...\n")
    
    for i, qa in enumerate(qa_data):
        question = qa["question"]
        expected = qa["answer"]
        
        try:
            start_time = time.time()
            
            # Use model.chat() - native ChatGLM method
            response, _ = model.chat(
                tokenizer, 
                question, 
                history=[],
                max_length=256,
                temperature=0.7
            )
            
            elapsed = time.time() - start_time
            
        except Exception as e:
            response = f"[ERROR: {str(e)[:80]}]"
            elapsed = 0
            errors += 1
        
        bleu1_c, bleu1_w = calculate_bleu(expected, response)
        
        print(f"Q{i+1}: {question}")
        print(f"  Expected: {expected}")
        print(f"  Model:    {response[:120]}{'...' if len(response) > 120 else ''}")
        print(f"  BLEU-1: C={bleu1_c:.4f} W={bleu1_w:.4f} | Time: {elapsed:.2f}s")
        print()
        
        results.append({
            "Model": "ChatGLM3-6B",
            "Q_ID": i + 1,
            "Question": question,
            "Expected": expected,
            "Model_Answer": response,
            "BLEU1_Char": round(bleu1_c, 4),
            "BLEU1_Word": round(bleu1_w, 4),
            "Time_Sec": round(elapsed, 2)
        })
    
    # Summary
    valid = [r for r in results if "[ERROR" not in r["Model_Answer"]]
    
    print("="*80)
    print(f"  RESULTS: {len(valid)}/100 valid, {errors} errors")
    print("="*80)
    
    if valid:
        avg_c = sum(r["BLEU1_Char"] for r in valid) / len(valid)
        avg_w = sum(r["BLEU1_Word"] for r in valid) / len(valid)
        avg_t = sum(r["Time_Sec"] for r in valid) / len(valid)
        print(f"Avg BLEU-1 (Char): {avg_c:.4f}")
        print(f"Avg BLEU-1 (Word): {avg_w:.4f}")
        print(f"Avg Time: {avg_t:.2f}s")
    
    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    df = pd.DataFrame(results)
    df.to_csv(f"chatglm3_eval_{ts}.csv", index=False, encoding="utf-8-sig")
    print(f"\n✓ Saved to chatglm3_eval_{ts}.csv")

if __name__ == "__main__":
    main()
