from transformers import AutoTokenizer, AutoModelForCausalLM

repo = "ErkaMarka/mongolian-qwen-7b-finetuned"

tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto", torch_dtype="auto")

print("✅ Loaded from HF successfully")
