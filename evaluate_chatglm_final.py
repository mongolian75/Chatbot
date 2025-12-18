"""ChatGLM3 evaluation with LoRA adapter - transformers 4.41.0"""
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
    if not candidate:
        return 0, 0
    smoothie = SmoothingFunction().method1
    try:
        bleu1_char = sentence_bleu([list(reference)], list(candidate), weights=(1,0,0,0), smoothing_function=smoothie)
        bleu1_word = sentence_bleu([reference.split()], candidate.split(), weights=(1,0,0,0), smoothing_function=smoothie)
        return round(bleu1_char, 4), round(bleu1_word, 4)
    except:
        return 0, 0

def main():
    print("="*70)
    print("  CHATGLM3 EVALUATION WITH LORA ADAPTER")
    print("="*70)
    
    qa_data = load_qa_data()
    print(f"Loaded {len(qa_data)} questions\n")
    
    from transformers import AutoTokenizer, AutoModel
    from peft import PeftModel
    
    base_model = "THUDM/chatglm3-6b"
    adapter_path = "./mongolian-chatglm3-finetuned"
    
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    
    print("Loading base model...")
    model = AutoModel.from_pretrained(
        base_model,
        trust_remote_code=True,
        torch_dtype=torch.float16
    ).cuda()
    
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
            response, _ = model.chat(tokenizer, question, history=[])
            elapsed = time.time() - start_time
        except Exception as e:
            response = f"[ERROR: {str(e)[:50]}]"
            elapsed = 0
        
        bleu1_c, bleu1_w = calculate_bleu(expected, response)
        
        print(f"Q{i+1}: {question}")
        print(f"  Expected: {expected}")
        print(f"  Model:    {response[:120]}{'...' if len(response) > 120 else ''}")
        print(f"  BLEU: C={bleu1_c:.4f} W={bleu1_w:.4f} | Time: {elapsed:.2f}s")
        print()
        
        results.append({
            "Model": "ChatGLM3-6B",
            "Question_ID": i + 1,
            "Question": question,
            "Expected_Answer": expected,
            "Model_Answer": response,
            "BLEU1_Char": bleu1_c,
            "BLEU1_Word": bleu1_w,
            "Response_Time_Sec": round(elapsed, 2)
        })
    
    # Summary
    valid = [r for r in results if "[ERROR" not in r["Model_Answer"]]
    
    print("="*70)
    print("  CHATGLM3 RESULTS")
    print("="*70)
    
    if valid:
        avg_c = sum(r["BLEU1_Char"] for r in valid) / len(valid)
        avg_w = sum(r["BLEU1_Word"] for r in valid) / len(valid)
        avg_t = sum(r["Response_Time_Sec"] for r in valid) / len(valid)
        
        print(f"Valid Answers: {len(valid)}/100")
        print(f"Avg BLEU-1 (Char): {avg_c:.4f}")
        print(f"Avg BLEU-1 (Word): {avg_w:.4f}")
        print(f"Avg Response Time: {avg_t:.2f}s")
    else:
        print("No valid results!")
    
    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    df = pd.DataFrame(results)
    csv_file = f"chatglm3_results_{ts}.csv"
    df.to_csv(csv_file, index=False, encoding='utf-8-sig')
    print(f"\n✓ Saved: {csv_file}")

if __name__ == "__main__":
    main()
