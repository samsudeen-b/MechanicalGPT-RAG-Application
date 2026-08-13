"""
main.py
-------
FastAPI backend for MechanicalGPT.

Wraps the same RAG pipeline (ChromaDB retrieval + Groq LLaMA-3.3-70b
generation) behind a REST API, so any frontend (HTML, React, mobile app)
can talk to it over HTTP instead of running inside Streamlit.

Run with:
    uvicorn main:app --reload --port 8000

Endpoints:
    GET  /health        -> quick check that the server + index are alive
    POST /chat           -> { "question": "..." } -> answer + sources
"""

import os
import time
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = "../chroma_db"          # points at the index built by ingest.py
COLLECTION_NAME = "maintenance_manuals"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 4
GROQ_MODEL = "llama-3.3-70b-versatile"

app = FastAPI(title="MechanicalGPT API")

# Allow the frontend (served from a different port/file) to call this API.
# For a faculty demo running everything on localhost this is fine;
# tighten allow_origins before deploying anywhere public.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Load models & index once at startup ----------
print("Loading embedding model...")
embedder = SentenceTransformer(EMBED_MODEL)

chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
try:
    collection = chroma_client.get_collection(COLLECTION_NAME)
    print(f"Loaded ChromaDB collection '{COLLECTION_NAME}' "
          f"with {collection.count()} chunks.")
except Exception:
    collection = None
    print("⚠️  No ChromaDB collection found. Run ingest.py first.")

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# ---------- Request / response schemas ----------
class ChatRequest(BaseModel):
    question: str


class Source(BaseModel):
    source: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    retrieval_seconds: float


# ---------- Core RAG logic (same as app.py, just callable via API now) ----------
def retrieve_context(question: str, top_k: int = TOP_K):
    query_embedding = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    return chunks, metadatas


def build_prompt(question: str, chunks, metadatas) -> str:
    context_blocks = []
    for chunk, meta in zip(chunks, metadatas):
        context_blocks.append(f"[Source: {meta['source']}, page {meta['page']}]\n{chunk}")
    context_text = "\n\n---\n\n".join(context_blocks)

    return f"""You are MechanicalGPT, an industrial maintenance assistant.
Answer the technician's question using ONLY the manual excerpts below.
If the excerpts don't contain the answer, say so honestly instead of guessing.
Always mention which manual/page the answer came from.

MANUAL EXCERPTS:
{context_text}

TECHNICIAN QUESTION:
{question}

ANSWER:"""


def ask_groq(prompt: str) -> str:
    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


# ---------- Routes ----------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "index_loaded": collection is not None,
        "chunks_indexed": collection.count() if collection else 0,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if collection is None:
        raise HTTPException(
            status_code=503,
            detail="No indexed manuals found. Run ingest.py first.",
        )
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    start = time.time()
    chunks, metadatas = retrieve_context(req.question)
    retrieval_seconds = time.time() - start

    prompt = build_prompt(req.question, chunks, metadatas)
    answer = ask_groq(prompt)

    sources = [Source(source=m["source"], page=m["page"]) for m in metadatas]
    return ChatResponse(answer=answer, sources=sources, retrieval_seconds=retrieval_seconds)