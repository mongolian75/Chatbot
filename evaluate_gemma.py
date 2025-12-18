"""Evaluate Gemma-2-9B fine-tuned model"""
import json
import time
import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import pandas as pd
from datetime import datetime

def load_qa_data(filepath="mongol_100_qa.json"):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def calculate_bleu(reference, candidate):
    if not candidate or "[ERROR" in candidate:
        return 0, 0, 0, 0
    smoothie = SmoothingFunction().method1
    try:
        bleu1_char = sentence_bleu([list(reference)], list(candidate), weights=(1,0,0,0), smoothing_function=smoothie)
        bleu4_char = sentence_bleu([list(reference)], list(candidate), weights=(0.25,0.25,0.25,0.25), smoothing_function=smoothie)
        bleu1_word = sentence_bleu([reference.split()], candidate.split(), weights=(1,0,0,0), smoothing_function=smoothie)
        bleu4_word = sentence_bleu([reference.split()], candidate.split(), weights=(0.25,0.25,0.25,0.25), smoothing_function=smoothie)
        return round(bleu1_char, 4), round(bleu4_char, 4), round(bleu1_word, 4), round(bleu4_word, 4)
    except:
        return 0, 0, 0, 0

def main():
    print("="*70)
    print("  GEMMA-2-9B EVALUATION")
    print("="*70)
    
    qa_data = load_qa_data()
    print(f"Loaded {len(qa_data)} questions\n")
    
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    
    base_model = "google/gemma-2-9b-it"
    adapter_path = "./mongolian-gemma2-finetuned"
    
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload()
    model.eval()
    
    print("✓ Model ready!\n")
    print("-"*70)
    
    results = []
    
    for i, qa in enumerate(qa_data):
        question = qa["question"]
        expected = qa["answer"]
        
        try:
            start_time = time.time()
            
            # Gemma-2 chat format
            prompt = f"<start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n"
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=200,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            elapsed = time.time() - start_time
            
        except Exception as e:
            response = f"[ERROR: {str(e)[:50]}]"
            elapsed = 0
        
        bleu1_c, bleu4_c, bleu1_w, bleu4_w = calculate_bleu(expected, response)
        
        print(f"Q{i+1}: {question}")
        print(f"  Expected: {expected}")
        print(f"  Model:    {response[:120]}{'...' if len(response) > 120 else ''}")
        print(f"  BLEU1(W): {bleu1_w:.4f} | Time: {elapsed:.2f}s")
        print()
        
        results.append({
            "Model": "Gemma2-9B",
            "Question_ID": i + 1,
            "Question": question,
            "Expected_Answer": expected,
            "Model_Answer": response,
            "BLEU1_Char": bleu1_c,
            "BLEU4_Char": bleu4_c,
            "BLEU1_Word": bleu1_w,
            "BLEU4_Word": bleu4_w,
            "Response_Time_Sec": round(elapsed, 2)
        })
    
    # Summary
    valid = [r for r in results if "[ERROR" not in r["Model_Answer"]]
    
    print("="*70)
    print("  GEMMA-2 RESULTS")
    print("="*70)
    
    if valid:
        avg_bleu1_c = sum(r["BLEU1_Char"] for r in valid) / len(valid)
        avg_bleu1_w = sum(r["BLEU1_Word"] for r in valid) / len(valid)
        avg_time = sum(r["Response_Time_Sec"] for r in valid) / len(valid)
        
        print(f"Valid Answers: {len(valid)}/100")
        print(f"Avg BLEU-1 (Char): {avg_bleu1_c:.4f}")
        print(f"Avg BLEU-1 (Word): {avg_bleu1_w:.4f}")
        print(f"Avg Response Time: {avg_time:.2f}s")
    
    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file = f"gemma2_results_{ts}.csv"
    df = pd.DataFrame(results)
    df.to_csv(csv_file, index=False, encoding='utf-8-sig')
    print(f"\n✓ Saved: {csv_file}")
    
    # Also save to standard eval format
    json_file = f"eval_gemma2_9b_{ts}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump({
            "model": "Gemma2-9B",
            "avg_bleu1_char": avg_bleu1_c if valid else 0,
            "avg_bleu1_word": avg_bleu1_w if valid else 0,
            "avg_time": avg_time if valid else 0,
            "results": results
        }, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved: {json_file}")

if __name__ == "__main__":
    main()
