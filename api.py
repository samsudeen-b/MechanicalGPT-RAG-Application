"""
api.py
------
FastAPI backend for MechanicalGPT's React/shadcn-ui frontend.
Reuses the exact retrieval + Groq logic from app.py so the Streamlit
app and the API stay behaviorally identical.

Run with (from project root):
    uvicorn api:app --reload --port 8000

Keep the shared constants below in sync with app.py and ingest.py.
"""
import os
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app import (  # reuse existing, working logic
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL,
    TOP_K,
    GROQ_MODEL,
    build_prompt,
    load_resources,
    retrieve_context,
)

load_dotenv()  # reads GROQ_API_KEY from a .env file

embedder, collection, groq_client = load_resources()

app = FastAPI(title="MechanicalGPT API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite default dev server
        "http://127.0.0.1:5173",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str


class Source(BaseModel):
    source: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    retrieval_time_s: float


@app.get("/api/health")
def health():
    return {"collection_exists": collection is not None}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    if collection is None:
        raise HTTPException(
            status_code=503,
            detail="No indexed manuals found. Run `python ingest.py` first.",
        )

    start = time.time()
    chunks, metadatas = retrieve_context(req.question, embedder, collection, TOP_K)
    retrieval_time_s = time.time() - start

    prompt = build_prompt(req.question, chunks, metadatas)
    answer = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    ).choices[0].message.content

    sources = [{"source": m["source"], "page": m["page"]} for m in metadatas]
    return ChatResponse(answer=answer, sources=sources, retrieval_time_s=retrieval_time_s)