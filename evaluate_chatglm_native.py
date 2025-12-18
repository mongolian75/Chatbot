"""
ChatGLM3 evaluation using native loading without PeftModel.generate()
"""
import json
import logging
import time
import torch
from pathlib import Path
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from transformers import AutoModel, AutoTokenizer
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
        return bleu1_char, bleu2_char, bleu4_char, bleu1_word, bleu2_word, bleu4_w
    except:
        return 0, 0, 0, 0, 0, 0

def main():
    model_path = "./mongolian-chatglm3-finetuned"
    base_model = "THUDM/chatglm3-6b"
    
    print("="*80)
    print("  CHATGLM3 EVALUATION - NATIVE METHOD")
    print("="*80)
    
    qa_data = load_qa_data()
    print(f"Loaded {len(qa_data)} questions\n")
    
    # Use AutoModel instead of AutoModelForCausalLM
    print("Loading ChatGLM3 with AutoModel...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModel.from_pretrained(base_model, trust_remote_code=True, torch_dtype=torch.float16).cuda()
    
    # Load LoRA weights manually
    print("Loading LoRA adapter...")
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, model_path)
    model = model.merge_and_unload()  # Merge LoRA into base model
    model.eval()
    
    print("Model loaded!\n")
    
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
            "BLEU1_Word": round(bleu1_w, 4),
            "Response_Time_Sec": round(elapsed, 2),
        })
    
    valid = [r for r in results if not r["Model_Answer"].startswith("[ERROR")]
    
    print("\n" + "="*80)
    if valid:
        print(f"Valid: {len(valid)}/100")
        print(f"Avg BLEU-1 (Char): {sum(r['BLEU1_Char'] for r in valid)/len(valid):.4f}")
        print(f"Avg BLEU-1 (Word): {sum(r['BLEU1_Word'] for r in valid)/len(valid):.4f}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df = pd.DataFrame(results)
    df.to_csv(f"eval_chatglm3_{timestamp}.csv", index=False, encoding='utf-8-sig')
    print(f"\n✓ Saved to eval_chatglm3_{timestamp}.csv")

if __name__ == "__main__":
    main()
