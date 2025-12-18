"""
Usage:
    python server_a100.py
    
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import logging
import uuid
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Mongolian Chatbot API", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
model = None
tokenizer = None
conversations: Dict[str, List] = {}
rag_system = None


class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 512
    use_rag: bool = False


class RAGAddRequest(BaseModel):
    texts: List[str]
    metadatas: Optional[List[Dict]] = None


def load_model(model_path: str = "./mongolian-qwen-7b-finetuned"):
    """Load fine-tuned model"""
    global model, tokenizer
    
    if model is not None:
        return model, tokenizer
    
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import json
    from pathlib import Path
    
    logger.info(f"Loading model from: {model_path}")
    
    if Path(f"{model_path}/adapter_config.json").exists():
        with open(f"{model_path}/training_config.json") as f:
            config = json.load(f)
        
        base_model = config['base_model']
        logger.info(f"Base model: {base_model}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, model_path)
        logger.info("✓ Loaded LoRA adapter")
    else:
        # Try loading base Qwen model
        model_name = "Qwen/Qwen2.5-7B-Instruct"
        logger.info(f"Loading base model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    
    model.eval()
    
    if torch.cuda.is_available():
        mem = torch.cuda.memory_allocated() / 1e9
        logger.info(f"✓ Model loaded! GPU memory: {mem:.1f} GB")
    
    return model, tokenizer


def generate_response(message: str, history: List[Dict], max_tokens: int = 512, temperature: float = 0.7):
    """Generate response"""
    global model, tokenizer
    
    if model is None:
        load_model()
    
    messages = [{"role": "system", "content": "Та Монгол хэлний мэдээний AI туслах байна. Хэрэглэгчид туслах, мэдээлэл өгөх үүрэгтэй."}]
    
    for h in history[-6:]:
        messages.append({"role": h["role"], "content": h["content"]})
    
    messages.append({"role": "user", "content": message})
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()


def get_rag_system():
    """Initialize RAG"""
    global rag_system
    
    if rag_system is not None:
        return rag_system
    
    from sentence_transformers import SentenceTransformer
    import numpy as np
    
    class SimpleRAG:
        def __init__(self):
            logger.info("Loading RAG embedder...")
            self.embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            self.documents = []
            self.embeddings = None
            self.metadatas = []
            logger.info("✓ RAG ready")
        
        def add_documents(self, texts: List[str], metadatas: List[Dict] = None):
            if not texts:
                return 0
            new_embeddings = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            if self.embeddings is None:
                self.embeddings = new_embeddings
            else:
                self.embeddings = np.vstack([self.embeddings, new_embeddings])
            self.documents.extend(texts)
            self.metadatas.extend(metadatas or [{} for _ in texts])
            return len(self.documents)
        
        def search(self, query: str, k: int = 3):
            if self.embeddings is None or len(self.documents) == 0:
                return []
            query_emb = self.embedder.encode([query], convert_to_numpy=True)
            similarities = np.dot(self.embeddings, query_emb.T).flatten()
            top_k = np.argsort(similarities)[-k:][::-1]
            results = []
            for idx in top_k:
                results.append({
                    "text": self.documents[idx],
                    "score": float(similarities[idx]),
                    "metadata": self.metadatas[idx]
                })
            return results
    
    rag_system = SimpleRAG()
    return rag_system


@app.get("/")
async def root():
    return {"message": "Mongolian Chatbot API", "status": "running"}


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "rag_documents": len(rag_system.documents) if rag_system else 0,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    conv_id = request.conversation_id or str(uuid.uuid4())
    
    if conv_id not in conversations:
        conversations[conv_id] = []
    
    history = conversations[conv_id]
    
    try:
        context = ""
        sources = []
        if request.use_rag:
            rag = get_rag_system()
            if rag.documents:
                results = rag.search(request.message, k=3)
                if results:
                    context = "\n\nХолбогдох мэдээлэл:\n"
                    for r in results:
                        context += f"- {r['text'][:400]}\n"
                        sources.append(r['metadata'].get('category', 'unknown'))
        
        full_message = request.message
        if context:
            full_message = f"{request.message}\n{context}"
        
        response = generate_response(full_message, history, max_tokens=request.max_tokens, temperature=request.temperature)
        
        history.append({"role": "user", "content": request.message})
        history.append({"role": "assistant", "content": response})
        
        if len(history) > 20:
            conversations[conv_id] = history[-20:]
        
        return {
            "content": response,
            "model": "mongolian-qwen-7b",
            "conversation_id": conv_id,
            "used_rag": bool(context),
            "sources": sources if sources else None,
        }
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(500, str(e))


@app.post("/rag/add")
async def rag_add(request: RAGAddRequest):
    try:
        rag = get_rag_system()
        total = rag.add_documents(request.texts, request.metadatas)
        return {"added": len(request.texts), "total": total}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/rag/stats")
async def rag_stats():
    if rag_system:
        return {"total_documents": len(rag_system.documents)}
    return {"total_documents": 0}


if __name__ == "__main__":
    import uvicorn
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="./mongolian-qwen-7b-finetuned")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    
    print("="*60)
    print("  MONGOLIAN CHATBOT SERVER")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("="*60)
    
    # Pre-load model
    load_model(args.model)
    
    print(f"\nServer starting on http://{args.host}:{args.port}")
    print(f"API Docs: http://{args.host}:{args.port}/docs")
    print("="*60)
    
    uvicorn.run(app, host=args.host, port=args.port)
