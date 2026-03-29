import os
import shutil
import json
from typing import List, Tuple
from pathlib import Path
from fastapi import UploadFile, HTTPException

from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from langchain_classic.chains import create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from model import (
    vector_store,
    chat_history_store,
    UPLOAD_DIR,
    ChatResponse,
    ProcessDataFolderResponse,
)

DATA_DIR = "data"
PROCESSED_FILES_TRACKER = os.path.join(DATA_DIR, ".processed_files.json")
FALLBACK_RESPONSE = "This information is not present in the provided document."

## --- 1. RAG CHAIN BUILDER ---
def get_v1_rag_components():
    """
    Builds the RAG chain using LangChain LCEL patterns.
    """
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:14b-instruct")
    llm = ChatOllama(
        model=ollama_model,
        temperature=0.0,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )

    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 5, "score_threshold": 0.35},
    )

    context_system_prompt = (
        "Given a chat history and the latest user question which might reference "
        "context in the chat history, formulate a standalone question which can be "
        "understood without the chat history. Do NOT answer the question."
    )
    context_prompt = ChatPromptTemplate.from_messages([
        ("system", context_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_retriever = create_history_aware_retriever(llm, retriever, context_prompt)

    qa_system_prompt = (
        "You are a strict document assistant. Use only the retrieved context to answer. "
        "Do not use outside knowledge, assumptions, or guesses. "
        f"If the answer is not present in the context, reply exactly with: {FALLBACK_RESPONSE}\n\n"
        "CONTEXT:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    return history_retriever, question_answer_chain

# --- 2. FILE PROCESSING ---
async def ingest_files(files: List[UploadFile]) -> Tuple[int, int]:
    if not files:
        raise HTTPException(status_code=400, detail="No files received. Upload at least one PDF or DOCX file.")

    documents = []
    files_with_text = 0

    os.makedirs(UPLOAD_DIR, exist_ok=True)

    for file in files:
        filename = (file.filename or "uploaded_document").strip()
        safe_filename = Path(filename).name
        if not safe_filename:
            raise HTTPException(status_code=400, detail="One of the uploaded files has an invalid filename.")

        file_path = os.path.join(UPLOAD_DIR, safe_filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        lowercase_name = safe_filename.lower()
        if lowercase_name.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        elif lowercase_name.endswith(".docx"):
            loader = Docx2txtLoader(file_path)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type for {safe_filename}. Only PDF and DOCX are allowed.",
            )

        try:
            docs = loader.load()
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Could not read {safe_filename}. Ensure it is a valid PDF/DOCX and not corrupted."
                ),
            ) from exc

        text_docs = [doc for doc in docs if doc.page_content and doc.page_content.strip()]
        if text_docs:
            files_with_text += 1
            documents.extend(text_docs)

    if not documents:
        raise HTTPException(
            status_code=400,
            detail=(
                "No extractable text was found in the uploaded file(s). "
                "If the PDF is scanned/image-based, run OCR first and upload a text-extractable PDF or DOCX."
            ),
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = splitter.split_documents(documents)

    if not splits:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file(s) were read but no text chunks could be created.",
        )

    vector_store.add_documents(splits)
    # persist Chroma after ingestion
    if isinstance(vector_store, Chroma):
        vector_store.persist()

    return files_with_text, len(splits)

# --- 3. CHAT ORCHESTRATION ---
async def generate_chat_response(session_id: str, query: str) -> ChatResponse:
    if session_id not in chat_history_store:
        chat_history_store[session_id] = []

    history_retriever, question_answer_chain = get_v1_rag_components()
    context_docs = history_retriever.invoke({
        "input": query,
        "chat_history": chat_history_store[session_id],
    })

    if not context_docs:
        answer = FALLBACK_RESPONSE
        citations = []
    else:
        answer = question_answer_chain.invoke({
            "input": query,
            "chat_history": chat_history_store[session_id],
            "context": context_docs,
        })

        if not isinstance(answer, str):
            answer = str(answer)
        answer = answer.strip()

        if not answer:
            answer = FALLBACK_RESPONSE

        normalized = answer.lower()
        uncertain_markers = (
            "i don't know",
            "i do not know",
            "not in the context",
            "not provided",
            "cannot find",
            "can't find",
            "not available",
        )
        if any(marker in normalized for marker in uncertain_markers):
            answer = FALLBACK_RESPONSE

        if answer == FALLBACK_RESPONSE:
            citations = []
        else:
            raw_sources = [d.metadata.get("source", "Unknown") for d in context_docs]
            citations = sorted(set(os.path.basename(s) for s in raw_sources if s))

    chat_history_store[session_id].extend([
        HumanMessage(content=query),
        AIMessage(content=answer),
    ])

    return ChatResponse(answer=answer, citations=citations)

def reset_session(session_id: str):
    if session_id in chat_history_store:
        chat_history_store[session_id] = []

# --- 4. BATCH PROCESS DATA FOLDER ---
def _load_processed_files() -> set:
    """Load the set of already processed files from tracker."""
    if os.path.exists(PROCESSED_FILES_TRACKER):
        try:
            with open(PROCESSED_FILES_TRACKER, "r") as f:
                data = json.load(f)
                return set(data.get("processed_files", []))
        except:
            return set()
    return set()

def _save_processed_files(processed_files: set):
    """Save the set of processed files to tracker."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(PROCESSED_FILES_TRACKER, "w") as f:
        json.dump({"processed_files": list(processed_files)}, f, indent=2)

async def process_data_folder() -> ProcessDataFolderResponse:
    """
    Process all PDF and DOCX files in the data/ folder.
    Tracks processed files to avoid reprocessing.
    """
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)
        return ProcessDataFolderResponse(
            message="Data folder created but empty",
            total_files=0,
            successfully_processed=0,
            skipped_files=0,
            failed_files=0,
            processed_file_names=[],
            skipped_file_names=[],
            failed_file_names=[],
            chunks_stored=0
        )

    # Load already processed files
    processed_tracker = _load_processed_files()
    
    # Find all PDF and DOCX files in data folder
    all_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith((".pdf", ".docx"))]
    
    if not all_files:
        return ProcessDataFolderResponse(
            message="No PDF or DOCX files found in data folder",
            total_files=0,
            successfully_processed=0,
            skipped_files=0,
            failed_files=0,
            processed_file_names=[],
            skipped_file_names=[],
            failed_file_names=[],
            chunks_stored=0
        )
    
    successfully_processed = []
    skipped_files = []
    failed_files = []
    total_chunks = 0
    
    for filename in all_files:
        # Skip if already processed
        if filename in processed_tracker:
            skipped_files.append(filename)
            continue
        
        file_path = os.path.join(DATA_DIR, filename)
        
        try:
            if filename.lower().endswith(".pdf"):
                loader = PyPDFLoader(file_path)
            else:
                loader = Docx2txtLoader(file_path)
            documents = loader.load()
            
            # Split into chunks
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = splitter.split_documents(documents)
            
            # Add to vector store
            if splits:
                vector_store.add_documents(splits)
                total_chunks += len(splits)
            
            # Mark as successfully processed
            successfully_processed.append(filename)
            processed_tracker.add(filename)
            
        except Exception as e:
            failed_files.append(filename)
            print(f"Error processing {filename}: {str(e)}")
    
    # Persist vector store
    if successfully_processed and isinstance(vector_store, Chroma):
        vector_store.persist()
    
    # Update processed files tracker
    if successfully_processed:
        _save_processed_files(processed_tracker)
    
    return ProcessDataFolderResponse(
        message="Data folder processing complete",
        total_files=len(all_files),
        successfully_processed=len(successfully_processed),
        skipped_files=len(skipped_files),
        failed_files=len(failed_files),
        processed_file_names=successfully_processed,
        skipped_file_names=skipped_files,
        failed_file_names=failed_files,
        chunks_stored=total_chunks
    )