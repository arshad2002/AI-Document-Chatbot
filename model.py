import os
from typing import Dict, List
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import BaseMessage
from langchain_chroma import Chroma

load_dotenv()

# Local embeddings (maintained package)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

PERSIST_DIR = "chroma_db_ollama"
UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

vector_store = Chroma(
    collection_name="operational_manual_xyz_v1",
    persist_directory=PERSIST_DIR,
    embedding_function=embeddings,
)

# In-memory chat history store
chat_history_store: Dict[str, List[BaseMessage]] = {}

class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Session identifier")
    query: str = Field(..., description="User query")

class ChatResponse(BaseModel):
    answer: str
    citations: List[str] = []

class ResetRequest(BaseModel):
    session_id: str

class ProcessDataFolderResponse(BaseModel):
    message: str
    total_files: int
    successfully_processed: int
    skipped_files: int
    failed_files: int
    processed_file_names: List[str]
    skipped_file_names: List[str]
    failed_file_names: List[str]
    chunks_stored: int