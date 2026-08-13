# 🔧 MechanicalGPT

**AI-powered industrial maintenance assistant using Retrieval-Augmented Generation (RAG).**

MechanicalGPT allows technicians to ask questions about equipment manuals and receive grounded answers based on the relevant sections of the indexed manuals. The system retrieves the most relevant manual chunks using semantic search and uses **Groq's LLaMA 3.3 70B** model to generate the final response.

## 🚀 Features

* 📄 PDF manual ingestion and text extraction
* ✂️ Overlapping text chunking for better retrieval
* 🧠 Sentence-Transformers embeddings
* 🔎 Semantic search using ChromaDB
* 🤖 LLaMA 3.3 70B generation through Groq
* 📚 Source manual and page references
* ⚡ FastAPI REST API
* 💬 Interactive HTML frontend
* 🖥️ Streamlit interface
* 🩺 API health-check endpoint
* 🔐 API key stored securely through environment variables

## 🧠 How It Works

MechanicalGPT follows a Retrieval-Augmented Generation pipeline:

```text
PDF Manual
    │
    ▼
PDF Text Extraction
    │
    ▼
Text Chunking
    │
    ▼
Sentence-Transformer Embeddings
    │
    ▼
ChromaDB Vector Store
    │
    │
    │ User asks a question
    ▼
Question Embedding
    │
    ▼
Semantic Search
    │
    ▼
Top Relevant Manual Chunks
    │
    ▼
Grounded Prompt
    │
    ▼
Groq — LLaMA 3.3 70B
    │
    ▼
Answer + Source Pages
```

The system is designed to answer using the retrieved manual excerpts rather than relying on unsupported information.

## 🏗️ Project Architecture

```text
                    ┌─────────────────────┐
                    │       User          │
                    └──────────┬──────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
                 ▼                           ▼
        ┌─────────────────┐        ┌─────────────────┐
        │    Streamlit    │        │  HTML Frontend  │
        │     app.py      │        │  index.html     │
        └────────┬────────┘        └────────┬────────┘
                 │                         │
                 │                         ▼
                 │                ┌─────────────────┐
                 │                │     FastAPI     │
                 │                │  backend/main.py│
                 │                └────────┬────────┘
                 │                         │
                 └────────────┬────────────┘
                              ▼
                    ┌───────────────────┐
                    │   RAG Pipeline    │
                    └────────┬──────────┘
                             │
             ┌───────────────┼────────────────┐
             ▼               ▼                ▼
      ┌────────────┐  ┌────────────┐   ┌────────────┐
      │ Embeddings │  │  ChromaDB  │   │    Groq    │
      │ MiniLM     │  │  Retrieval │   │ LLaMA 3.3  │
      └────────────┘  └────────────┘   └────────────┘
```

## 📂 Project Structure

```text
MachanicalAI/
│
├── backend/
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   └── index.html
│
├── data/
│   └── MM-HP001-rev-B.pdf
│
├── debug/
│   ├── debug_pdf.py
│   └── debug_pdf2.py
│
├── app.py
├── api.py
├── ingest.py
├── requirements.txt
├── .gitignore
└── README.md
```

> `chroma_db/`, `.venv/`, `.env`, and Python cache files are intentionally excluded from Git.

## 🛠️ Technologies Used

### Backend

* Python
* FastAPI
* Pydantic
* Uvicorn

### AI / RAG

* Sentence-Transformers
* `all-MiniLM-L6-v2`
* ChromaDB
* Groq
* LLaMA 3.3 70B

### Document Processing

* PyPDF

### Frontend

* HTML
* CSS
* JavaScript

### Alternative Interface

* Streamlit

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MachanicalAI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For the FastAPI backend:

```bash
pip install -r backend/requirements.txt
```

## 🔑 Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit `.env` to GitHub.

The repository already includes `.gitignore` rules to prevent environment secrets from being uploaded.

## 📚 Build the Vector Database

Before asking questions, the PDF manuals need to be indexed.

Place PDF manuals inside:

```text
data/
```

Then run:

```bash
python ingest.py
```

The ingestion process:

1. Reads PDF files from `data/`
2. Extracts text page by page
3. Splits text into overlapping chunks
4. Generates embeddings using `all-MiniLM-L6-v2`
5. Stores the embeddings and metadata in ChromaDB

The generated `chroma_db/` directory is ignored by Git.

## ▶️ Run the FastAPI Backend

From the project root:

```bash
cd backend
uvicorn main:app --reload --port 8001
```

The API will be available at:

```text
http://localhost:8001
```

### Health Check

```http
GET /health
```

Example response:

```json
{
  "status": "ok",
  "index_loaded": true,
  "chunks_indexed": 100
}
```

### Chat Endpoint

```http
POST /chat
```

Request:

```json
{
  "question": "Why does the hydraulic pump lose pressure under load?"
}
```

The API returns the generated answer together with retrieved manual sources and retrieval timing.

## 🌐 Run the Frontend

The frontend is a standalone HTML interface.

Open:

```text
frontend/index.html
```

The frontend communicates with the FastAPI backend running on:

```text
http://localhost:8001
```

## 🖥️ Run the Streamlit Interface

MechanicalGPT also includes a Streamlit interface.

From the project root:

```bash
streamlit run app.py
```

This provides an alternative interface for interacting with the same RAG workflow.

## 🔍 Retrieval Configuration

The current system uses:

```text
Embedding Model:
all-MiniLM-L6-v2

Chunk Size:
500 characters

Chunk Overlap:
100 characters

Retrieved Chunks:
Top 4

LLM:
LLaMA 3.3 70B Versatile
```

These settings can be adjusted in the project source code.

## 🔐 Security

The Groq API key is loaded from the environment:

```python
os.getenv("GROQ_API_KEY")
```

The actual API key should never be placed directly inside source code or committed to GitHub.

## 📌 Current Limitations

* The frontend currently uses a localhost API URL for development.
* The system currently focuses on text-based PDF extraction.
* ChromaDB is generated locally and is not stored in the repository.
* The system depends on the quality and completeness of the supplied manuals.
* Production deployment would require stricter CORS configuration and environment-specific API URLs.

## 🔮 Future Improvements

* User authentication and authorization
* Multiple manual collections
* Document upload through the UI
* Streaming LLM responses
* Conversation memory
* Improved chunking strategies
* Hybrid keyword + semantic search
* Reranking retrieved documents
* Production database integration
* Cloud deployment
* Monitoring and logging
* Role-based access for maintenance teams

## 🎯 Project Goal

MechanicalGPT was developed to explore how **Generative AI and RAG can be applied to industrial maintenance**, allowing technicians to interact with technical documentation through natural language while maintaining references to the original manual pages.

---

**Built with Python, FastAPI, ChromaDB, Sentence-Transformers, Groq, LLaMA, HTML, CSS and JavaScript.**
