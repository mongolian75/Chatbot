"""
Add Mongolian tokens from mongolian-nlp to fine-tuned models
"""
import os
import json
import pandas as pd
import gzip
from pathlib import Path
from transformers import AutoTokenizer

def load_mongolian_tokens():
    tokens = set()
    special_chars = ["Ө", "ө", "Ү", "ү", "Ң", "ң", "Ё", "ё"]
    
    # 1. Most frequent words
    print("Loading most frequent words...")
    df = pd.read_csv("mongolian-nlp/datasets/most_frequent_words.csv")
    for word in df['word'].dropna():
        word = str(word).strip()
        if word and len(word) > 1:
            tokens.add(word)
    print(f"  Added {len(df)} frequent words")
    
    # 2. Abbreviations
    print("Loading abbreviations...")
    abbrev_count = 0
    with open("mongolian-nlp/datasets/mongolian_abbreviations.csv", 'r', encoding='utf-8') as f:
        for line in f:
            if '|' in line:
                parts = line.strip().split('|')
                tokens.add(parts[0].strip())
                for word in parts[1].split():
                    if len(word) > 1:
                        tokens.add(word)
                abbrev_count += 1
    print(f"  Added {abbrev_count} abbreviations")
    
    # 3. Districts
    print("Loading districts...")
    df = pd.read_csv("mongolian-nlp/datasets/districts.csv")
    for col in df.columns:
        for place in df[col].dropna():
            for word in str(place).strip().split():
                if len(word) > 1:
                    tokens.add(word)
    
    # 4. Countries
    print("Loading countries...")
    df = pd.read_csv("mongolian-nlp/datasets/countries.csv")
    for col in df.columns:
        for name in df[col].dropna():
            for word in str(name).strip().split():
                if len(word) > 1:
                    tokens.add(word)
    
    # 5. NER entities
    print("Loading NER entities...")
    ner_count = 0
    try:
        with gzip.open("mongolian-nlp/datasets/NER_v1.0.json.gz", 'rt', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    text = data.get('text', '')
                    for start, end, label in data.get('labels', []):
                        entity = text[start:end].strip()
                        for word in entity.split():
                            if len(word) > 1:
                                tokens.add(word)
                                ner_count += 1
                except:
                    continue
        print(f"  Added {ner_count} NER entities")
    except Exception as e:
        print(f"  NER loading error: {e}")
    
    # 6. Special chars
    for char in special_chars:
        tokens.add(char)
    
    # 7. Suffixes
    suffixes = ["ийн", "ын", "ний", "ны", "ийг", "ыг", "аас", "ээс", "оос", "өөс",
                "руу", "рүү", "луу", "лүү", "тай", "тэй", "той", "даа", "дээ"]
    for s in suffixes:
        tokens.add(s)
    
    # Filter
    filtered = []
    for t in tokens:
        t = str(t).strip()
        if not t or t.isdigit():
            continue
        if len(t) == 1 and t not in special_chars:
            continue
        filtered.append(t)
    
    print(f"\nTotal unique tokens: {len(filtered)}")
    return sorted(filtered)

def add_tokens_to_model(model_path, base_model, mongolian_tokens):
    print(f"\n{'='*60}")
    print(f"  Adding tokens to: {model_path}")
    print(f"{'='*60}")
    
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        return None
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except:
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    original_size = len(tokenizer)
    print(f"  Original vocab: {original_size}")
    
    existing = set(tokenizer.get_vocab().keys())
    new_tokens = [t for t in mongolian_tokens if t not in existing]
    print(f"  New tokens: {len(new_tokens)}")
    
    if new_tokens:
        num_added = tokenizer.add_tokens(new_tokens)
        print(f"  Added: {num_added}")
        print(f"  New vocab: {len(tokenizer)}")
        tokenizer.save_pretrained(model_path)
        
        with open(f"{model_path}/mongolian_tokens_info.json", "w", encoding="utf-8") as f:
            json.dump({"original": original_size, "new": len(tokenizer), "added": num_added}, f)
        
        return num_added
    return 0

def test_tokenization(model_path, text):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        tokens = tokenizer.tokenize(text)
        print(f"  '{text[:30]}...' -> {len(tokens)} tokens")
    except Exception as e:
        print(f"  Error: {e}")

def main():
    print("="*60)
    print("  MONGOLIAN TOKEN ADDITION")
    print("="*60)
    
    mongolian_tokens = load_mongolian_tokens()
    
    with open("mongolian_tokens_list.txt", "w", encoding="utf-8") as f:
        for t in mongolian_tokens:
            f.write(f"{t}\n")
    print(f"Saved to: mongolian_tokens_list.txt")
    
    models = [
        ("Qwen-3B", "./mongolian-qwen-3b-finetuned", "Qwen/Qwen2.5-3B-Instruct"),
        ("Qwen-7B", "./mongolian-qwen-7b-finetuned", "Qwen/Qwen2.5-7B-Instruct"),
        ("Mistral-7B", "./mongolian-mistral-finetuned", "mistralai/Mistral-7B-Instruct-v0.2"),
        ("Gemma2-9B", "./mongolian-gemma2-finetuned", "google/gemma-2-9b-it"),
    ]
    
    results = []
    for name, path, base in models:
        if Path(path).exists():
            added = add_tokens_to_model(path, base, mongolian_tokens)
            results.append((name, added or 0))
        else:
            print(f"\nSkipping {name}")
    
    print("\n" + "="*60)
    print("  TEST")
    print("="*60)
    test_text = "Монгол улсын нийслэл Улаанбаатар хот юм."
    for name, path, base in models:
        if Path(path).exists():
            print(f"\n{name}:")
            test_tokenization(path, test_text)
    
    print("\n" + "="*60)
    print("  SUMMARY")
    print("="*60)
    for name, added in results:
        print(f"  {name}: +{added} tokens")
    
    print("\n✅ Done!")

if __name__ == "__main__":
    main()
