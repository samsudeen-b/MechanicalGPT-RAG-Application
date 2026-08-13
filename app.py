"""
app.py
------
Step 2 of MechanicalGPT.
Streamlit UI: technician types a question about a machine, the app
retrieves the most relevant manual chunks from ChromaDB (semantic search),
then sends those chunks + the question to Groq (LLaMA-3.3-70b) to get a
grounded answer.
 
Run with:
    streamlit run app.py
"""
 
import os
import time
import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
from dotenv import load_dotenv
 
load_dotenv()  # reads GROQ_API_KEY from a .env file
 
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "maintenance_manuals"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 4  # how many chunks to retrieve per question
GROQ_MODEL = "llama-3.3-70b-versatile"
 
st.set_page_config(page_title="MechanicalGPT", page_icon="🔧", layout="centered")
 
 
@st.cache_resource
def load_resources():
    embedder = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        collection = None
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return embedder, collection, groq_client
 
 
def retrieve_context(question, embedder, collection, top_k=TOP_K):
    """Semantic search: turns the question into a vector and finds the
    closest manual chunks in ChromaDB."""
    query_embedding = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
 
    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    return chunks, metadatas
 
 
def build_prompt(question, chunks, metadatas):
    """Stitches retrieved chunks into a grounded prompt for the LLM,
    citing the source manual + page for each piece of context."""
    context_blocks = []
    for chunk, meta in zip(chunks, metadatas):
        context_blocks.append(
            f"[Source: {meta['source']}, page {meta['page']}]\n{chunk}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)
 
    prompt = f"""You are MechanicalGPT, an industrial maintenance assistant.
Answer the technician's question using ONLY the manual excerpts below.
If the excerpts don't contain the answer, say so honestly instead of guessing.
Always mention which manual/page the answer came from.
 
MANUAL EXCERPTS:
{context_text}
 
TECHNICIAN QUESTION:
{question}
 
ANSWER:"""
    return prompt
 
 
def ask_groq(client, prompt):
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content
 
 
# ---------------- UI ----------------
 
st.title("🔧 MechanicalGPT")
st.caption("AI-powered industrial maintenance assistant — ask your equipment manuals anything.")
 
embedder, collection, groq_client = load_resources()
 
if collection is None:
    st.error(
        "No indexed manuals found. Run `python ingest.py` first "
        "(after putting PDF manuals in the `data/` folder)."
    )
    st.stop()
 
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
 
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
 
question = st.chat_input("e.g. Why does the hydraulic pump lose pressure under load?")
 
if question:
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
 
    with st.chat_message("assistant"):
        with st.spinner("Searching manuals..."):
            start = time.time()
            chunks, metadatas = retrieve_context(question, embedder, collection)
            retrieval_time = time.time() - start
 
        with st.spinner("Thinking..."):
            prompt = build_prompt(question, chunks, metadatas)
            answer = ask_groq(groq_client, prompt)
 
        st.markdown(answer)
        with st.expander(f"📄 Sources used (retrieved in {retrieval_time:.2f}s)"):
            for meta in metadatas:
                st.write(f"- {meta['source']}, page {meta['page']}")
 
    st.session_state.chat_history.append({"role": "assistant", "content": answer})