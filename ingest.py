"""
ingest.py
---------
Step 1 of MechanicalGPT.
Reads all PDF manuals from data/, splits them into overlapping chunks,
embeds each chunk with Sentence-Transformers, and stores everything in
a persistent ChromaDB collection so app.py can search it later.

Run this ONCE (and again whenever you add new manuals):
    python ingest.py
"""
import os
import glob
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

DATA_DIR = "data"                # put your PDF manuals here
CHROMA_DIR = "chroma_db"         # ChromaDB will save its files here
COLLECTION_NAME = "maintenance_manuals"
CHUNK_SIZE = 500                 # characters per chunk
CHUNK_OVERLAP = 100              # overlap so context isn't cut mid-sentence
EMBED_MODEL = "all-MiniLM-L6-v2" # small, fast, good-quality embedding model


def extract_text_from_pdf(pdf_path):
    """Pulls raw text out of every page of a PDF, tagging each page number."""
    reader = PdfReader(pdf_path)
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": page_num, "text": text})
    return pages


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Splits long text into overlapping chunks so retrieval stays precise."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def build_index():
    os.makedirs(DATA_DIR, exist_ok=True)
    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))

    if not pdf_files:
        print(f"⚠️  No PDFs found in '{DATA_DIR}/'. Add manuals there and re-run.")
        return

    print(f"Found {len(pdf_files)} PDF(s). Loading embedding model...")
    embedder = SentenceTransformer(EMBED_MODEL)

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    doc_id = 0
    for pdf_path in pdf_files:
        manual_name = os.path.basename(pdf_path)
        print(f"Processing: {manual_name}")
        pages = extract_text_from_pdf(pdf_path)

        all_chunks, all_metadatas, all_ids = [], [], []
        for page in pages:
            for chunk in chunk_text(page["text"]):
                if len(chunk.strip()) < 20:
                    continue
                all_chunks.append(chunk)
                all_metadatas.append({"source": manual_name, "page": page["page"]})
                all_ids.append(f"doc_{doc_id}")
                doc_id += 1

        if not all_chunks:
            continue

        print(f"  Embedding {len(all_chunks)} chunks...")
        embeddings = embedder.encode(all_chunks, show_progress_bar=False).tolist()

        collection.add(
            documents=all_chunks,
            embeddings=embeddings,
            metadatas=all_metadatas,
            ids=all_ids,
        )

    print(f"\n✅ Done. Indexed {doc_id} chunks from {len(pdf_files)} manual(s) into '{CHROMA_DIR}/'.")


if __name__ == "__main__":
    build_index()