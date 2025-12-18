"""ChatGLM3 evaluation - manual adapter loading"""
import json
import time
import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import pandas as pd
from datetime import datetime
from pathlib import Path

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
        return round(bleu1_char, 4), round(bleu1_word, 4)
    except:
        return 0, 0

def main():
    print("="*70)
    print("  CHATGLM3 EVALUATION - MANUAL ADAPTER LOADING")
    print("="*70)
    
    qa_data = load_qa_data()
    print(f"Loaded {len(qa_data)} questions\n")
    
    # Fix adapter config - remove incompatible fields
    adapter_path = "./mongolian-chatglm3-finetuned"
    config_path = f"{adapter_path}/adapter_config.json"
    
    print("Fixing adapter config...")
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Remove incompatible fields
    incompatible_fields = [
        'alora_invocation_tokens', 'arrow_config', 'corda_config', 
        'eva_config', 'ensure_weight_tying', 'lora_bias',
        'qalora_group_size', 'target_parameters', 'trainable_token_indices',
        'use_qalora'
    ]
    
    for field in incompatible_fields:
        if field in config:
            del config[field]
    
    # Save fixed config
    fixed_config_path = f"{adapter_path}/adapter_config_fixed.json"
    with open(fixed_config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Temporarily replace config
    import shutil
    backup_path = f"{adapter_path}/adapter_config_backup.json"
    shutil.copy(config_path, backup_path)
    shutil.copy(fixed_config_path, config_path)
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel
        
        base_model = "THUDM/chatglm3-6b"
        
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        
        print("Loading base model...")
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto"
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
                
                # Use manual generation since .chat() may not work
                prompt = f"<|user|>\n{question}\n<|assistant|>\n"
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=200,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id
                    )
                
                response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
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
        
    finally:
        # Restore original config
        shutil.copy(backup_path, config_path)
        print("✓ Original config restored")

if __name__ == "__main__":
    main()
