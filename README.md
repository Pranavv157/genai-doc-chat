# GenAI Document Chat (RAG)

Upload a PDF and ask questions using local LLM (Ollama).

## Features
- FastAPI backend
- PDF upload
- FAISS vector search
- LangChain RAG
- Ollama local LLM (no API cost)

## Run locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
