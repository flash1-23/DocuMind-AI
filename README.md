# DocuMind AI – Intelligent Document Assistant

An AI-powered Document Question-Answering assistant built with **Retrieval-Augmented Generation (RAG)**, **Sentence Transformer vector embeddings**, **ChromaDB**, **Streamlit**, and the modern **Google GenAI SDK (`google-genai`)**.

Upload PDF and TXT documents, index their content into persistent local vector storage, and ask natural-language questions grounded strictly in your uploaded sources with expandable citations.

---

## Features

- **Multi-Document Ingestion**: Upload multiple PDF and TXT files with type, header, size, and empty-file validation.
- **Recursive Text Chunking**: Splits documents with `RecursiveCharacterTextSplitter` (default `1000` characters, `200` overlap) while preserving filename, page number, and unique chunk IDs.
- **Semantic Vector Embeddings**: Generates normalized embeddings locally using `sentence-transformers/all-MiniLM-L6-v2`.
- **Persistent ChromaDB Vector Store**: Stores vectors on disk in `chroma_db/`, prevents duplicate indexing via SHA-256 content hashes, and supports per-document deletion or full collection clearing.
- **Grounded RAG Pipeline**: Retrieves top-K chunks (default `4`), builds a grounded prompt, and queries `gemini-3.5-flash-lite` via the official `google-genai` SDK.
- **Strict Hallucination Guardrail**: Responds with `"I couldn't find this information in the uploaded documents."` whenever context does not support the answer.
- **Expandable Source References**: Every answer displays source filename, page number, similarity score, and retrieved passage text.
- **Interactive Dark-Themed UI**: Session chat history, clear-chat button (without clearing indexed documents), indexing progress bar, and retrieval controls.

---

## Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.11+ |
| Web Interface | Streamlit |
| LLM SDK & Model | `google-genai` (`gemini-3.5-flash-lite`) |
| Vector Database | ChromaDB (persistent local storage) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| PDF Extraction | `pypdf` |
| Text Chunking | `langchain-text-splitters` |
| Configuration | `python-dotenv` |
| Testing | `pytest` |

---

## Project Architecture

```text
DocuMind-AI/
├── app.py                     # Streamlit UI and session management
├── config.py                  # Environment configuration and paths
├── document_processor.py      # PDF/TXT extraction and recursive chunking
├── embeddings.py              # Sentence Transformer embedding wrapper
├── vector_store.py            # ChromaDB persistence, dedup, search, delete
├── rag_pipeline.py            # Retrieval + Gemini grounded generation
├── requirements.txt           # Pinned compatible dependencies
├── .env.example               # API key and model config template
├── .gitignore                 # Excludes .env, uploads, and chroma_db
├── README.md                  # Documentation and PowerShell guide
├── data/
│   └── uploads/               # Stored copies of uploaded files
├── chroma_db/                 # Persistent ChromaDB vector store
├── utils/
│   ├── __init__.py
│   └── helpers.py             # Validation, sanitization, SHA-256 hashing
└── tests/
    ├── test_document_processor.py
    ├── test_embeddings.py
    ├── test_vector_store.py
    └── test_rag_pipeline.py
```

---

## Installation & Setup (Windows PowerShell)

### 1. Create and enter the project directory

```powershell
mkdir DocuMind-AI
cd DocuMind-AI
```

### 2. Create and activate a Python virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks activation, run:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### 3. Upgrade pip and install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure your Gemini API key

```powershell
Copy-Item .env.example .env
notepad .env
```

Replace `your_gemini_api_key_here` with your real Gemini API key:

```env
GEMINI_API_KEY=your_actual_api_key_here
```

### 5. Run the application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## How to Use

1. Open the left sidebar under **Document Library**.
2. Drag and drop one or more `.pdf` or `.txt` files.
3. Click **Process & Index Documents** and wait for the indexing progress bar to finish.
4. Type any question in the chat input at the bottom of the main window.
5. Expand **Source References** below any response to verify the exact filename, page number, similarity score, and retrieved passage.
6. Use **Remove** next to any document to delete it and its vector chunks, or **Clear All Documents** to reset the index.
7. Click **Clear Chat** to reset conversation history without losing indexed documents.

---

## Running Tests

Execute the automated test suite (external Gemini calls are mocked):

```powershell
pytest -v
```

---

## Troubleshooting

| Issue | Solution |
| --- | --- |
| `Missing GEMINI_API_KEY` | Confirm `.env` exists in the project root and contains a valid `GEMINI_API_KEY`. |
| `No readable text was found` on PDF | The PDF may be scanned/image-only. Run OCR first or upload a text-selectable PDF. |
| Slow first startup | The first run downloads `all-MiniLM-L6-v2` (~90 MB). Subsequent runs load from local cache. |
| PowerShell script execution disabled | Run `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser`. |
| `chromadb` SQLite or build error on Windows | Ensure Python 3.11 or 3.12 (64-bit) is installed and Visual C++ Build Tools are available if compiling wheels. |
