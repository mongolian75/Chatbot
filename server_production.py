"""
Mongolian Chatbot Production Server
With database, .env config, and RAG
"""

import os
import uuid
import logging
from datetime import datetime
from typing import Optional, List, Dict
from contextlib import asynccontextmanager

import torch
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, String, Text, DateTime, Integer
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============ DATABASE SETUP ============
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./chatbot.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Conversation(Base):
    __tablename__ = "conversations"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    title = Column(String, default="New Chat")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class Message(Base):
    __tablename__ = "messages"
    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(String, index=True)
    role = Column(String)  # user or assistant
    content = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True, autoincrement=True)
    content = Column(Text)
    category = Column(String)
    source = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)

# Create tables
Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ============ MODELS ============
class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 512
    use_rag: bool = False

class ChatResponse(BaseModel):
    content: str
    conversation_id: str
    model: str
    used_rag: bool = False

class ConversationResponse(BaseModel):
    id: str
    title: str
    created_at: datetime
    message_count: int

class RAGAddRequest(BaseModel):
    texts: List[str]
    categories: Optional[List[str]] = None

# ============ GLOBAL STATE ============
model = None
tokenizer = None
rag_system = None

# ============ MODEL LOADING ============
def load_model():
    global model, tokenizer
    
    if model is not None:
        return model, tokenizer
    
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import json
    from pathlib import Path
    
    model_path = os.getenv("MODEL_PATH", "./mongolian-qwen-3b-finetuned")
    base_model = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
    
    logger.info(f"Loading model from: {model_path}")
    
    if Path(f"{model_path}/adapter_config.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, model_path)
        logger.info("Loaded fine-tuned LoRA model")
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        logger.info("Loaded base model")
    
    model.eval()
    logger.info(f"Model loaded on GPU: {torch.cuda.get_device_name(0)}")
    return model, tokenizer

def get_rag_system():
    global rag_system
    
    if not os.getenv("RAG_ENABLED", "true").lower() == "true":
        return None
    
    if rag_system is not None:
        return rag_system
    
    from sentence_transformers import SentenceTransformer
    import numpy as np
    
    class RAGSystem:
        def __init__(self):
            model_name = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
            logger.info(f"Loading RAG embedder: {model_name}")
            self.embedder = SentenceTransformer(model_name)
            self.documents = []
            self.embeddings = None
            self.categories = []
        
        def add_documents(self, texts: List[str], categories: List[str] = None):
            if not texts:
                return 0
            new_emb = self.embedder.encode(texts, convert_to_numpy=True)
            if self.embeddings is None:
                self.embeddings = new_emb
            else:
                self.embeddings = np.vstack([self.embeddings, new_emb])
            self.documents.extend(texts)
            self.categories.extend(categories or ["unknown"] * len(texts))
            return len(self.documents)
        
        def search(self, query: str, k: int = 3):
            if self.embeddings is None:
                return []
            import numpy as np
            query_emb = self.embedder.encode([query], convert_to_numpy=True)
            sims = np.dot(self.embeddings, query_emb.T).flatten()
            top_k = np.argsort(sims)[-k:][::-1]
            return [{"text": self.documents[i], "score": float(sims[i]), "category": self.categories[i]} for i in top_k]
    
    rag_system = RAGSystem()
    return rag_system

def generate_response(message: str, history: List[Dict], max_tokens: int = 512, temperature: float = 0.7):
    global model, tokenizer
    
    if model is None:
        load_model()
    
    messages = [{"role": "system", "content": "Та Монгол хэлний AI туслах байна. Хэрэглэгчид туслах үүрэгтэй."}]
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
    
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

# ============ APP SETUP ============
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting server...")
    load_model()
    if os.getenv("RAG_ENABLED", "true").lower() == "true":
        get_rag_system()
    yield
    logger.info("Shutting down...")

app = FastAPI(title="Mongolian Chatbot API", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============ ENDPOINTS ============
@app.get("/")
async def root():
    return {"message": "Mongolian Chatbot API", "status": "running"}

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "database": "connected",
        "rag_enabled": os.getenv("RAG_ENABLED", "true"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    # Get or create conversation
    if request.conversation_id:
        conv = db.query(Conversation).filter(Conversation.id == request.conversation_id).first()
        if not conv:
            conv = Conversation(id=request.conversation_id)
            db.add(conv)
    else:
        conv = Conversation()
        db.add(conv)
    db.commit()
    
    # Get history from database
    history_msgs = db.query(Message).filter(Message.conversation_id == conv.id).order_by(Message.created_at).all()
    history = [{"role": m.role, "content": m.content} for m in history_msgs]
    
    # RAG context
    context = ""
    if request.use_rag:
        rag = get_rag_system()
        if rag and rag.documents:
            results = rag.search(request.message, k=3)
            if results:
                context = "\n\nХолбогдох мэдээлэл:\n" + "\n".join([f"- {r['text'][:300]}" for r in results])
    
    full_message = request.message + context if context else request.message
    
    # Generate response
    response = generate_response(full_message, history, request.max_tokens, request.temperature)
    
    # Save messages to database
    db.add(Message(conversation_id=conv.id, role="user", content=request.message))
    db.add(Message(conversation_id=conv.id, role="assistant", content=response))
    db.commit()
    
    return ChatResponse(
        content=response,
        conversation_id=conv.id,
        model="mongolian-qwen-3b",
        used_rag=bool(context)
    )

@app.get("/conversations")
async def list_conversations(db: Session = Depends(get_db)):
    convs = db.query(Conversation).order_by(Conversation.updated_at.desc()).limit(50).all()
    result = []
    for c in convs:
        count = db.query(Message).filter(Message.conversation_id == c.id).count()
        result.append(ConversationResponse(id=c.id, title=c.title, created_at=c.created_at, message_count=count))
    return result

@app.get("/conversations/{conv_id}/messages")
async def get_messages(conv_id: str, db: Session = Depends(get_db)):
    msgs = db.query(Message).filter(Message.conversation_id == conv_id).order_by(Message.created_at).all()
    return [{"role": m.role, "content": m.content, "created_at": m.created_at} for m in msgs]

@app.delete("/conversations/{conv_id}")
async def delete_conversation(conv_id: str, db: Session = Depends(get_db)):
    db.query(Message).filter(Message.conversation_id == conv_id).delete()
    db.query(Conversation).filter(Conversation.id == conv_id).delete()
    db.commit()
    return {"deleted": conv_id}

@app.post("/rag/add")
async def rag_add(request: RAGAddRequest, db: Session = Depends(get_db)):
    rag = get_rag_system()
    if not rag:
        raise HTTPException(400, "RAG is disabled")
    
    total = rag.add_documents(request.texts, request.categories)
    
    # Save to database
    for i, text in enumerate(request.texts):
        cat = request.categories[i] if request.categories else "unknown"
        db.add(Document(content=text, category=cat))
    db.commit()
    
    return {"added": len(request.texts), "total": total}

@app.get("/rag/stats")
async def rag_stats(db: Session = Depends(get_db)):
    rag = get_rag_system()
    db_count = db.query(Document).count()
    return {
        "memory_documents": len(rag.documents) if rag else 0,
        "database_documents": db_count
    }

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    
    print("="*60)
    print("  MONGOLIAN CHATBOT - PRODUCTION SERVER")
    print("="*60)
    print(f"Host: {host}:{port}")
    print(f"Database: {DATABASE_URL}")
    print(f"Model: {os.getenv('MODEL_PATH')}")
    print("="*60)
    
    uvicorn.run(app, host=host, port=port)
