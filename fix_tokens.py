"""Fixed Mongolian token addition"""
import json
import pandas as pd
import gzip
from pathlib import Path
from transformers import AutoTokenizer

def load_mongolian_tokens():
    tokens = set()
    special_chars = ["Ө", "ө", "Ү", "ү", "Ң", "ң", "Ё", "ё"]
    
    print("Loading most frequent words...")
    df = pd.read_csv("mongolian-nlp/datasets/most_frequent_words.csv")
    for word in df['word'].dropna():
        word = str(word).strip()
        if word and len(word) > 1:
            tokens.add(word)
    print(f"  Added {len(df)} words")
    
    print("Loading abbreviations...")
    count = 0
    with open("mongolian-nlp/datasets/mongolian_abbreviations.csv", 'r', encoding='utf-8') as f:
        for line in f:
            if '|' in line:
                parts = line.strip().split('|')
                tokens.add(parts[0].strip())
                for word in parts[1].split():
                    if len(word) > 1:
                        tokens.add(word)
                count += 1
    print(f"  Added {count} abbreviations")
    
    print("Loading districts...")
    df = pd.read_csv("mongolian-nlp/datasets/districts.csv")
    for col in df.columns:
        for place in df[col].dropna():
            for word in str(place).strip().split():
                if len(word) > 1:
                    tokens.add(word)
    
    print("Loading countries...")
    df = pd.read_csv("mongolian-nlp/datasets/countries.csv", sep='|')
    for col in df.columns:
        for name in df[col].dropna():
            for word in str(name).strip().split():
                if len(word) > 1:
                    tokens.add(word)
    print(f"  Added countries")
    
    print("Loading NER...")
    ner_count = 0
    try:
        with gzip.open("mongolian-nlp/datasets/NER_v1.0.json.gz", 'rt', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    for start, end, label in data.get('labels', []):
                        entity = data['text'][start:end].strip()
                        for word in entity.split():
                            if len(word) > 1:
                                tokens.add(word)
                                ner_count += 1
                except:
                    continue
        print(f"  Added {ner_count} NER entities")
    except:
        pass
    
    for char in special_chars:
        tokens.add(char)
    
    suffixes = ["ийн", "ын", "ний", "ны", "ийг", "ыг", "аас", "ээс", "оос", "өөс",
                "руу", "рүү", "луу", "лүү", "тай", "тэй", "той", "даа", "дээ"]
    for s in suffixes:
        tokens.add(s)
    
    filtered = [t for t in tokens if t and len(str(t).strip()) > 0 and not str(t).isdigit()]
    print(f"\nTotal tokens: {len(filtered)}")
    return sorted(filtered)

def add_tokens(path, base, tokens):
    print(f"\n{'='*50}")
    print(f"  {path}")
    print(f"{'='*50}")
    
    if not Path(path).exists():
        print("  Not found")
        return 0
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except:
        tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    orig = len(tokenizer)
    existing = set(tokenizer.get_vocab().keys())
    new = [t for t in tokens if t not in existing]
    
    print(f"  Original: {orig}")
    print(f"  New tokens: {len(new)}")
    
    if new:
        added = tokenizer.add_tokens(new)
        print(f"  Added: {added}")
        tokenizer.save_pretrained(path)
        return added
    return 0

def main():
    print("="*50)
    print("  MONGOLIAN TOKENS")
    print("="*50)
    
    tokens = load_mongolian_tokens()
    
    with open("mongolian_tokens_list.txt", "w", encoding="utf-8") as f:
        for t in tokens:
            f.write(f"{t}\n")
    
    models = [
        ("./mongolian-qwen-3b-finetuned", "Qwen/Qwen2.5-3B-Instruct"),
        ("./mongolian-qwen-7b-finetuned", "Qwen/Qwen2.5-7B-Instruct"),
        ("./mongolian-mistral-finetuned", "mistralai/Mistral-7B-Instruct-v0.2"),
        ("./mongolian-gemma2-finetuned", "google/gemma-2-9b-it"),
    ]
    
    for path, base in models:
        add_tokens(path, base, tokens)
    
    print("\n" + "="*50)
    print("  DONE!")
    print("="*50)

if __name__ == "__main__":
    main()
