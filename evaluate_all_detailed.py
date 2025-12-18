"""
Comprehensive evaluation of all Mongolian models
Saves detailed Q&A results for each model to CSV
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
    "ChatGLM3-6B": {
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

def load_model(model_info):
    path = model_info["path"]
    base = model_info["base"]
    
    if not Path(path).exists():
        return None, None
    
    logger.info(f"Loading model from {path}...")
    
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
        
        return model, tokenizer
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return None, None

def generate_answer(model, tokenizer, question, model_type, max_tokens=200):
    try:
        start_time = time.time()
        
        if model_type == "qwen":
            messages = [
                {"role": "system", "content": "Та Монгол хэлний AI туслах байна. Асуултад товч бөгөөд зөв хариулна уу."},
                {"role": "user", "content": question}
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        elif model_type == "chatglm":
            text = f"<|user|>\n{question}\n<|assistant|>\n"
        elif model_type == "mistral":
            text = f"<s>[INST] {question} [/INST]"
        else:
            text = question
        
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        elapsed = time.time() - start_time
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response.strip(), elapsed
        
    except Exception as e:
        logger.error(f"Generation error: {e}")
        return f"[ERROR: {str(e)[:100]}]", 0.0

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

def evaluate_model(model_name, model_info, qa_data):
    model, tokenizer = load_model(model_info)
    if model is None:
        logger.error(f"Could not load {model_name}")
        return None
    
    results = []
    
    print(f"\n{'='*80}")
    print(f"  EVALUATING: {model_name}")
    print(f"{'='*80}\n")
    
    for i, qa in enumerate(qa_data):
        question = qa["question"]
        expected = qa["answer"]
        
        response, elapsed = generate_answer(model, tokenizer, question, model_info["type"])
        bleu1_c, bleu2_c, bleu4_c, bleu1_w, bleu2_w, bleu4_w = calculate_bleu(expected, response)
        
        # Print progress
        print(f"Q{i+1}: {question}")
        print(f"  Expected: {expected}")
        print(f"  Model:    {response[:150]}{'...' if len(response) > 150 else ''}")
        print(f"  BLEU-1(W): {bleu1_w:.4f} | Time: {elapsed:.2f}s")
        print()
        
        results.append({
            "Model": model_name,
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
        
        if (i + 1) % 20 == 0:
            logger.info(f"Progress: {i+1}/{len(qa_data)}")
    
    # Clear GPU memory
    del model
    torch.cuda.empty_cache()
    
    return results

def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("="*80)
    print("  MONGOLIAN MODEL EVALUATION - COMPREHENSIVE")
    print("="*80)
    
    qa_data = load_qa_data()
    print(f"\nLoaded {len(qa_data)} questions\n")
    
    all_detailed_results = []
    model_summaries = []
    
    for name, info in MODELS.items():
        if not Path(info["path"]).exists():
            print(f"⚠ Skipping {name} - not found at {info['path']}")
            continue
        
        try:
            results = evaluate_model(name, info, qa_data)
            if results:
                all_detailed_results.extend(results)
                
                # Calculate summary for this model
                valid_results = [r for r in results if not r["Model_Answer"].startswith("[ERROR")]
                if valid_results:
                    model_summaries.append({
                        "Model": name,
                        "Base_Model": info["base"],
                        "Total_Questions": len(results),
                        "Valid_Answers": len(valid_results),
                        "Errors": len(results) - len(valid_results),
                        "Avg_BLEU1_Char": round(sum(r["BLEU1_Char"] for r in valid_results) / len(valid_results), 4),
                        "Avg_BLEU2_Char": round(sum(r["BLEU2_Char"] for r in valid_results) / len(valid_results), 4),
                        "Avg_BLEU4_Char": round(sum(r["BLEU4_Char"] for r in valid_results) / len(valid_results), 4),
                        "Avg_BLEU1_Word": round(sum(r["BLEU1_Word"] for r in valid_results) / len(valid_results), 4),
                        "Avg_BLEU2_Word": round(sum(r["BLEU2_Word"] for r in valid_results) / len(valid_results), 4),
                        "Avg_BLEU4_Word": round(sum(r["BLEU4_Word"] for r in valid_results) / len(valid_results), 4),
                        "Avg_Response_Time": round(sum(r["Response_Time_Sec"] for r in valid_results) / len(valid_results), 2),
                        "Avg_Answer_Length": round(sum(r["Answer_Length"] for r in valid_results) / len(valid_results), 0)
                    })
                
        except Exception as e:
            logger.error(f"Failed to evaluate {name}: {e}")
    
    # Save detailed results to CSV
    detailed_csv = f"evaluation_detailed_{timestamp}.csv"
    df_detailed = pd.DataFrame(all_detailed_results)
    df_detailed.to_csv(detailed_csv, index=False, encoding='utf-8-sig')
    print(f"\n✓ Detailed results saved to: {detailed_csv}")
    
    # Save summary to CSV
    summary_csv = f"evaluation_summary_{timestamp}.csv"
    df_summary = pd.DataFrame(model_summaries)
    df_summary.to_csv(summary_csv, index=False, encoding='utf-8-sig')
    print(f"✓ Summary saved to: {summary_csv}")
    
    # Save to JSON for complete data
    json_file = f"evaluation_complete_{timestamp}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump({
            "timestamp": timestamp,
            "total_questions": len(qa_data),
            "models_evaluated": len(model_summaries),
            "summaries": model_summaries,
            "detailed_results": all_detailed_results
        }, f, ensure_ascii=False, indent=2)
    print(f"✓ Complete JSON saved to: {json_file}")
    
    # Print summary table
    print("\n" + "="*100)
    print("  FINAL SUMMARY")
    print("="*100)
    print(f"\n{'Model':<15} {'BLEU1(C)':<10} {'BLEU1(W)':<10} {'BLEU4(W)':<10} {'Avg Time':<10} {'Valid/Total':<12}")
    print("-"*70)
    
    for s in model_summaries:
        print(f"{s['Model']:<15} {s['Avg_BLEU1_Char']:<10.4f} {s['Avg_BLEU1_Word']:<10.4f} {s['Avg_BLEU4_Word']:<10.4f} {s['Avg_Response_Time']:<10.2f}s {s['Valid_Answers']}/{s['Total_Questions']}")
    
    print("-"*70)
    
    if model_summaries:
        best = max(model_summaries, key=lambda x: x['Avg_BLEU1_Word'])
        print(f"\n🏆 BEST MODEL: {best['Model']}")
        print(f"   BLEU-1 (Word): {best['Avg_BLEU1_Word']:.4f}")
        print(f"   BLEU-1 (Char): {best['Avg_BLEU1_Char']:.4f}")
        print(f"   Avg Response Time: {best['Avg_Response_Time']:.2f}s")
    
    # Print sample comparison
    print("\n" + "="*100)
    print("  SAMPLE COMPARISON (First 5 Questions)")
    print("="*100)
    
    for i in range(min(5, len(qa_data))):
        print(f"\nQ{i+1}: {qa_data[i]['question']}")
        print(f"Expected: {qa_data[i]['answer']}")
        for r in all_detailed_results:
            if r['Question_ID'] == i + 1:
                ans = r['Model_Answer'][:80] + ('...' if len(r['Model_Answer']) > 80 else '')
                print(f"  [{r['Model']}] {ans} (BLEU: {r['BLEU1_Word']:.4f})")
    
    print("\n" + "="*100)
    print("  FILES CREATED:")
    print("="*100)
    print(f"  1. {detailed_csv} - All Q&A with scores for each model")
    print(f"  2. {summary_csv} - Model comparison summary")
    print(f"  3. {json_file} - Complete data in JSON format")

if __name__ == "__main__":
    main()
