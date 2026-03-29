from typing import List
from fastapi import FastAPI, UploadFile, File

# Import Logic & Schemas
import controller
from model import ChatRequest, ChatResponse, ResetRequest, ProcessDataFolderResponse

app = FastAPI(
    title="Operational Manual XYZ RAG",
    description="RAG Architecture using LangChain & Ollama",
    version="1.2.6"
)

@app.post("/upload", summary="Ingest Documents")
async def upload_endpoint(files: List[UploadFile] = File(...)):
    count_files, count_chunks = await controller.ingest_files(files)
    return {
        "message": "Ingestion Successful",
        "files_processed": count_files,
        "chunks_stored": count_chunks
    }

@app.post("/chat", response_model=ChatResponse, summary="Chat with Document")
async def chat_endpoint(request: ChatRequest):
    return await controller.generate_chat_response(request.session_id, request.query)

@app.post("/reset", summary="Reset Session History")
async def reset_endpoint(request: ResetRequest):
    controller.reset_session(request.session_id)
    return {"message": f"History cleared for session {request.session_id}"}

@app.post("/process-data-folder", response_model=ProcessDataFolderResponse, summary="Process PDF/DOCX from Data Folder")
async def process_data_folder_endpoint():
    """Process all PDF and DOCX files in the data/ folder and store them in the vector database."""
    return await controller.process_data_folder()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)