"""Test ChatGLM3 base model first"""
import torch

print("Testing ChatGLM3 base model...")

from transformers import AutoTokenizer, AutoModel

base_model = "THUDM/chatglm3-6b"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

print("Loading model...")
model = AutoModel.from_pretrained(
    base_model,
    trust_remote_code=True,
    torch_dtype=torch.float16
).cuda()

model.eval()

print("\nTesting chat...")
question = "Монгол улсын нийслэл хот юу вэ?"

response, _ = model.chat(tokenizer, question, history=[])
print(f"Q: {question}")
print(f"A: {response}")

print("\n✓ Base model works!")
