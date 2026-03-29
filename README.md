# 📋 Operational Manual XYZ RAG Chatbot

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot powered by **LangChain**, **Ollama (local LLM)**, **FastAPI**, and **Chroma** for answering questions about internal operational manuals.

## ✨ Features

✅ **FastAPI + Swagger UI**  
✅ **Document ingestion (PDF/DOCX)**  
✅ **RAG**: retrieval + generation with local Ollama  
✅ **Vector search**: Chroma (SQLite persistence) + local embeddings  
✅ **Conversation memory per session**  
✅ **Source citations**  
✅ **Strict “answer from context” prompting

---

## 🚀 Quick Start

- Python 3.12
- Ollama installed and running

```bash
ollama serve &
ollama pull qwen3.5:9b  # or llama3.1:8b
uv sync
```

Create .env:
```
OLLAMA_MODEL=qwen3.5:9b
```

Run:
```bash
uv run main.py
```

The API will be available at: `http://localhost:8000`  
Swagger UI: `http://localhost:8000/docs`

---

## 🧠 How It Works

1) **Ingestion**: load PDFs/DOCXs → chunk → local embeddings → store in Chroma (SQLite).
2) **Query**: history-aware retriever → top-k chunks → Ollama generates answer from context.
3) Returns answer + citations; updates session memory.

---

## 📚 API Endpoints

### 1. Upload Documents
**POST** `/upload`

Upload documents (PDF or DOCX files) to the vector database.

**Request:**
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "files=@Operational_Manual_XYZ_Company.pdf" \
  -F "files=@Operational_Manual_XYZ_Safety_Guidelines.docx"
```

**Response:**
```json
{
  "message": "Ingestion Successful",
  "files_processed": 2,
  "chunks_stored": 47
}
```

---

### 2. Chat with Document Bot
**POST** `/chat`

Ask questions about uploaded documents. The bot uses conversation history for context.

If an answer is not found in the document context, the API returns exactly:

"This information is not present in the provided document."

**Request:**
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "user123",
    "query": "What is the onboarding process for new employees?"
  }'
```

**Response:**
```json
{
  "answer": "The onboarding process starts with HR verification of required identity and employment documents.",
  "citations": ["Operational_Manual_XYZ_Company.pdf"]
}
```

**Follow-up (Conversation Memory):**
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "user123",
    "query": "What happens after document verification?"
  }'
```

**Response:**
```json
{
  "answer": "After verification, the employee receives role-specific orientation and mandatory operational briefings.",
  "citations": ["Operational_Manual_XYZ_Company.pdf"]
}
```

---

### 3. Reset Session History
**POST** `/reset`

Clear conversation history for a specific session.

**Request:**
```bash
curl -X POST "http://localhost:8000/reset" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user123"}'
```

**Response:**
```json
{
  "message": "History cleared for session user123"
}
```

---

## 📁 Project Structure

```
rag_operational_manual_xyz/
├── main.py              # FastAPI app with endpoints
├── controller.py        # RAG chain logic + file processing
├── model .py            # Schemas + Vector store setup
├── pyproject.toml       # Dependencies
├── .env                 # API keys (not committed)
├── .env.example         # Template for environment variables
├── uploaded_docs/       # Uploaded document files (auto-created)
├── chroma_db_ollama/    # Vector database (auto-created)
└── data/                # Sample operational manuals (optional)
```

---

## 🔧 Tech Stack

- **LLM**: Ollama (qwen2.5:14b-instruct by default)
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Vector DB**: Chroma (SQLite)
- **Framework**: FastAPI + LangChain
- **Document Loaders**: PyPDFLoader, Docx2txtLoader
- **Memory**: In-memory session store (Dict)

---

## 🧪 Example Use Cases

### Operations Team
```json
Query: "How are leave requests processed?"
Answer: "Leave requests are submitted through the HR portal and require manager approval before final confirmation."
```

### Compliance Team
```json
Query: "What is the safety incident reporting procedure?"
Answer: "Safety incidents must be reported within 2 hours using Form SI-12, followed by supervisor review and compliance logging."
```

---

## 🚨 Known Limitations

- **In-memory chat history**: use Redis/DB for persistence if needed.

---

## 🛠️ Development

### Run with hot reload
```bash
uvicorn main:app --reload
```

### Test API endpoints
Use Swagger UI at `http://localhost:8000/docs` or:
```bash
# Upload a document
curl -X POST http://localhost:8000/upload -F "files=@test.pdf"

# Chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test", "query": "What is the equipment maintenance schedule?"}'
```

---

## 📝 License

MIT License

---

## 🤝 Contributing

Contributions welcome! Please open an issue first to discuss proposed changes.

---

## 📮 Support

For questions or issues, please open a GitHub issue.
