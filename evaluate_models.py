"""
Evaluate all fine-tuned models using BLEU score
Fixed version - handles ChatGLM compatibility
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import nltk
try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt')

MODELS = {
    "Qwen-3B": {
        "path": "./mongolian-qwen-3b-finetuned",
        "base": "Qwen/Qwen2.5-3B-Instruct",
        "format": "qwen"
    },
    "ChatGLM3": {
        "path": "./mongolian-chatglm3-finetuned",
        "base": "THUDM/chatglm3-6b",
        "format": "chatglm"
    },
    "Mistral": {
        "path": "./mongolian-mistral-finetuned",
        "base": "mistralai/Mistral-7B-Instruct-v0.2",
        "format": "mistral"
    },
    "Gemma2": {
        "path": "./mongolian-gemma2-finetuned",
        "base": "google/gemma-2-9b-it",
        "format": "gemma"
    }
}

def load_qa_data(filepath="mongol_100_qa.json"):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def format_prompt(question, format_type):
    if format_type == "qwen":
        return f"<|im_start|>system\nТа Монгол хэлний AI туслах байна.<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    elif format_type == "chatglm":
        return question  # ChatGLM uses its own chat method
    elif format_type == "mistral":
        return f"<s>[INST] {question} [/INST]"
    elif format_type == "gemma":
        return f"<start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n"
    return question

def load_model(model_info):
    path = model_info["path"]
    base = model_info["base"]
    format_type = model_info["format"]
    
    if not Path(path).exists():
        logger.warning(f"Model not found: {path}")
        return None, None
    
    logger.info(f"Loading {path}...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        if Path(f"{path}/adapter_config.json").exists():
            model = AutoModelForCausalLM.from_pretrained(
                base,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            model = PeftModel.from_pretrained(model, path)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
        
        model.eval()
        return model, tokenizer
    except Exception as e:
        logger.error(f"Failed to load {path}: {e}")
        return None, None

def generate_answer(model, tokenizer, question, format_type, max_tokens=128):
    try:
        start_time = time.time()
        
        # Special handling for ChatGLM
        if format_type == "chatglm":
            try:
                response, _ = model.chat(tokenizer, question, history=[])
                elapsed = time.time() - start_time
                return response.strip(), elapsed
            except:
                # Fallback to standard generation
                prompt = f"问：{question}\n答："
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=tokenizer.eos_token_id
                    )
                elapsed = time.time() - start_time
                response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                return response.strip(), elapsed
        
        # Standard generation for other models
        prompt = format_prompt(question, format_type)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        elapsed = time.time() - start_time
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response.strip(), elapsed
    
    except Exception as e:
        logger.error(f"Generation error: {e}")
        return "", 0.0

def calculate_bleu(reference, candidate):
    if not candidate:
        return 0, 0, 0, 0, 0, 0
    
    smoothie = SmoothingFunction().method1
    
    ref_tokens = list(reference)
    cand_tokens = list(candidate)
    ref_words = reference.split()
    cand_words = candidate.split()
    
    try:
        bleu1_char = sentence_bleu([ref_tokens], cand_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        bleu2_char = sentence_bleu([ref_tokens], cand_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
        bleu4_char = sentence_bleu([ref_tokens], cand_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        bleu1_word = sentence_bleu([ref_words], cand_words, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        bleu2_word = sentence_bleu([ref_words], cand_words, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
        bleu4_word = sentence_bleu([ref_words], cand_words, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
    except:
        return 0, 0, 0, 0, 0, 0
    
    return bleu1_char, bleu2_char, bleu4_char, bleu1_word, bleu2_word, bleu4_word

def evaluate_model(model_name, model_info, qa_data):
    model, tokenizer = load_model(model_info)
    if model is None:
        return None
    
    results = []
    total_time = 0
    errors = 0
    
    logger.info(f"Evaluating {model_name} on {len(qa_data)} questions...")
    
    for i, qa in enumerate(qa_data):
        question = qa["question"]
        reference = qa["answer"]
        
        try:
            response, elapsed = generate_answer(model, tokenizer, question, model_info["format"])
            total_time += elapsed
            
            if not response:
                errors += 1
                continue
            
            bleu1_c, bleu2_c, bleu4_c, bleu1_w, bleu2_w, bleu4_w = calculate_bleu(reference, response)
            
            results.append({
                "question": question,
                "reference": reference,
                "response": response,
                "bleu1_char": bleu1_c,
                "bleu2_char": bleu2_c,
                "bleu4_char": bleu4_c,
                "bleu1_word": bleu1_w,
                "bleu2_word": bleu2_w,
                "bleu4_word": bleu4_w,
                "time": elapsed
            })
        except Exception as e:
            logger.error(f"Error on question {i}: {e}")
            errors += 1
        
        if (i + 1) % 10 == 0:
            logger.info(f"  Progress: {i+1}/{len(qa_data)}")
    
    # Clear GPU memory
    del model
    torch.cuda.empty_cache()
    
    if not results:
        logger.error(f"No results for {model_name}")
        return None
    
    logger.info(f"  Completed with {errors} errors")
    
    return {
        "model": model_name,
        "results": results,
        "avg_bleu1_char": sum(r["bleu1_char"] for r in results) / len(results),
        "avg_bleu2_char": sum(r["bleu2_char"] for r in results) / len(results),
        "avg_bleu4_char": sum(r["bleu4_char"] for r in results) / len(results),
        "avg_bleu1_word": sum(r["bleu1_word"] for r in results) / len(results),
        "avg_bleu2_word": sum(r["bleu2_word"] for r in results) / len(results),
        "avg_bleu4_word": sum(r["bleu4_word"] for r in results) / len(results),
        "avg_time": total_time / len(results),
        "total_time": total_time,
        "errors": errors
    }

def main():
    logger.info("="*60)
    logger.info("  MONGOLIAN MODEL EVALUATION")
    logger.info("="*60)
    
    qa_data = load_qa_data()
    logger.info(f"Loaded {len(qa_data)} questions")
    
    all_results = []
    
    for name, info in MODELS.items():
        if Path(info["path"]).exists():
            try:
                result = evaluate_model(name, info, qa_data)
                if result:
                    all_results.append(result)
            except Exception as e:
                logger.error(f"Failed to evaluate {name}: {e}")
        else:
            logger.warning(f"Skipping {name} - not found")
    
    print("\n" + "="*80)
    print("  EVALUATION RESULTS")
    print("="*80)
    print(f"\n{'Model':<15} {'BLEU-1(C)':<12} {'BLEU-2(C)':<12} {'BLEU-4(C)':<12} {'BLEU-1(W)':<12} {'Avg Time':<10}")
    print("-"*80)
    
    for r in all_results:
        print(f"{r['model']:<15} {r['avg_bleu1_char']:<12.4f} {r['avg_bleu2_char']:<12.4f} {r['avg_bleu4_char']:<12.4f} {r['avg_bleu1_word']:<12.4f} {r['avg_time']:<10.2f}s")
    
    print("-"*80)
    
    if all_results:
        best = max(all_results, key=lambda x: x['avg_bleu1_word'])
        print(f"\n🏆 Best Model: {best['model']} (BLEU-1 Word: {best['avg_bleu1_word']:.4f})")
    
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    logger.info("\nDetailed results saved to: evaluation_results.json")
    
    summary = []
    for r in all_results:
        summary.append({
            "Model": r["model"],
            "BLEU-1 (Char)": round(r["avg_bleu1_char"], 4),
            "BLEU-2 (Char)": round(r["avg_bleu2_char"], 4),
            "BLEU-4 (Char)": round(r["avg_bleu4_char"], 4),
            "BLEU-1 (Word)": round(r["avg_bleu1_word"], 4),
            "BLEU-2 (Word)": round(r["avg_bleu2_word"], 4),
            "BLEU-4 (Word)": round(r["avg_bleu4_word"], 4),
            "Avg Time (s)": round(r["avg_time"], 2),
            "Errors": r["errors"]
        })
    
    df = pd.DataFrame(summary)
    df.to_csv("evaluation_summary.csv", index=False)
    logger.info("Summary saved to: evaluation_summary.csv")
    print("\n")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
