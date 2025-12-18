"""
Fixed ChatGLM3 evaluation - uses model.chat() method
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_qa_data(filepath="mongol_100_qa.json"):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def calculate_bleu(reference, candidate):
    if not candidate or candidate.startswith("[ERROR"):
        return 0, 0, 0, 0, 0, 0
    
    smoothie = SmoothingFunction().method1
    ref_chars = list(reference)
    cand_chars = list(candidate)
    ref_words = reference.split()
    cand_words = candidate.split()
    
    try:
        bleu1_char = sentence_bleu([ref_chars], cand_chars, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        bleu2_char = sentence_bleu([ref_chars], cand_chars, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
        bleu4_char = sentence_bleu([ref_chars], cand_chars, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        bleu1_word = sentence_bleu([ref_words], cand_words, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        bleu2_word = sentence_bleu([ref_words], cand_words, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
        bleu4_word = sentence_bleu([ref_words], cand_words, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        return bleu1_char, bleu2_char, bleu4_char, bleu1_word, bleu2_word, bleu4_word
    except:
        return 0, 0, 0, 0, 0, 0

def main():
    model_path = "./mongolian-chatglm3-finetuned"
    base_model = "THUDM/chatglm3-6b"
    
    print("="*80)
    print("  CHATGLM3 EVALUATION - FIXED VERSION")
    print("="*80)
    
    # Load QA data
    qa_data = load_qa_data()
    print(f"Loaded {len(qa_data)} questions\n")
    
    # Load tokenizer and base model
    print("Loading ChatGLM3 base model...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    
    # Load model without device_map to avoid issues
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        trust_remote_code=True
    ).cuda()
    
    # Load LoRA adapter
    print("Loading fine-tuned adapter...")
    model = PeftModel.from_pretrained(model, model_path)
    model.eval()
    
    print("Model loaded successfully!\n")
    
    results = []
    
    for i, qa in enumerate(qa_data):
        question = qa["question"]
        expected = qa["answer"]
        
        try:
            start_time = time.time()
            
            # Use ChatGLM's native chat method
            response, history = model.chat(tokenizer, question, history=[])
            
            elapsed = time.time() - start_time
            
        except Exception as e1:
            # Fallback: manual generation
            try:
                start_time = time.time()
                
                prompt = f"<|user|>\n{question}\n<|assistant|>\n"
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                
                with torch.no_grad():
                    outputs = model.generate(
                        input_ids=inputs.input_ids,
                        max_new_tokens=200,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                
                elapsed = time.time() - start_time
                response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                
            except Exception as e2:
                response = f"[ERROR: {str(e2)[:50]}]"
                elapsed = 0
        
        bleu1_c, bleu2_c, bleu4_c, bleu1_w, bleu2_w, bleu4_w = calculate_bleu(expected, response)
        
        print(f"Q{i+1}: {question}")
        print(f"  Expected: {expected}")
        print(f"  Model:    {response[:150]}{'...' if len(response) > 150 else ''}")
        print(f"  BLEU-1(W): {bleu1_w:.4f} | Time: {elapsed:.2f}s")
        print()
        
        results.append({
            "Model": "ChatGLM3-6B",
            "Question_ID": i + 1,
            "Question": question,
            "Expected_Answer": expected,
            "Model_Answer": response,
            "BLEU1_Char": round(bleu1_c, 4),
            "BLEU2_Char": round(bleu2_c, 4),
            "BLEU4_Char": round(bleu4_c, 4),
            "BLEU1_Word": round(bleu1_w, 4),
            "BLEU2_Word": round(bleu2_w, 4),
            "BLEU4_Word": round(bleu4_w, 4),
            "Response_Time_Sec": round(elapsed, 2),
            "Answer_Length": len(response),
            "Expected_Length": len(expected)
        })
    
    # Calculate summary
    valid_results = [r for r in results if not r["Model_Answer"].startswith("[ERROR")]
    
    print("\n" + "="*80)
    print("  CHATGLM3 RESULTS")
    print("="*80)
    
    if valid_results:
        avg_bleu1_c = sum(r["BLEU1_Char"] for r in valid_results) / len(valid_results)
        avg_bleu1_w = sum(r["BLEU1_Word"] for r in valid_results) / len(valid_results)
        avg_time = sum(r["Response_Time_Sec"] for r in valid_results) / len(valid_results)
        
        print(f"\nValid Answers: {len(valid_results)}/{len(results)}")
        print(f"Avg BLEU-1 (Char): {avg_bleu1_c:.4f}")
        print(f"Avg BLEU-1 (Word): {avg_bleu1_w:.4f}")
        print(f"Avg Response Time: {avg_time:.2f}s")
    else:
        print("\nNo valid results!")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    csv_file = f"evaluation_chatglm3_{timestamp}.csv"
    df = pd.DataFrame(results)
    df.to_csv(csv_file, index=False, encoding='utf-8-sig')
    print(f"\n✓ Results saved to: {csv_file}")
    
    json_file = f"evaluation_chatglm3_{timestamp}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"✓ JSON saved to: {json_file}")

if __name__ == "__main__":
    main()
