import os
import shutil
import time
import chromadb
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import ollama
from pypdf import PdfReader

app = FastAPI(title="DocSync Multi-Doc Enterprise Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize ChromaDB Persistent Storage
chroma_client = chromadb.PersistentClient(path="./docsync_db")
collection = chroma_client.get_or_create_collection(name="document_chunks")

def chunk_text_with_overlap(text, chunk_size=700, chunk_overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += (chunk_size - chunk_overlap)
    return [c for c in chunks if c]

# ==========================================
# 1. RETRIEVE ALL ACTIVE UNIQUE UPLOADED FILES
# ==========================================
@app.get("/api/files")
async def get_uploaded_files():
    """Queries the active collection database to return a unique inventory array of tracking file names"""
    try:
        # Fetch existing items from database tracking only structural metadata keys
        db_data = collection.get(include=["metadatas"])
        metadatas = db_data.get("metadatas", [])
        
        # Extract unique document names
        unique_files = list(set([meta["source_file"] for meta in metadatas if "source_file" in meta]))
        return {"files": unique_files}
    except Exception as e:
        return {"files": []}

# ==========================================
# 2. APPEND MULTI-DOC INGESTION ROUTER
# ==========================================
@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    
    if ext not in [".pdf", ".txt"]:
        raise HTTPException(status_code=400, detail="Invalid format.")
    
    # Secure storage directory path creation
    os.makedirs("./uploaded_docs", exist_ok=True)
    target_path = f"./uploaded_docs/{filename}"
    
    with open(target_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    raw_text = ""
    if ext == ".pdf":
        reader = PdfReader(target_path)
        for page in reader.pages:
            text = page.extract_text()
            if text:
                raw_text += text + "\n"
    else:
        with open(target_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="No readable text.")

    chunks = chunk_text_with_overlap(raw_text, chunk_size=700, chunk_overlap=100)

    # Note: We NO LONGER delete the collection here! We append new files.
    # However, to avoid duplicate vectors if a user re-uploads the SAME file, we wipe existing matching IDs first.
    existing = collection.get(where={"source_file": filename})
    if existing and existing["ids"]:
        collection.delete(ids=existing["ids"])

    print(f"Hydrating ChromaDB with {len(chunks)} fragments for: {filename}")
    
    BATCH_SIZE = 25
    for i in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[i:i + BATCH_SIZE]
        batch_ids = [f"{filename}_chunk_{j}" for j in range(i, i + len(batch_chunks))]
        batch_embeddings = []
        batch_metadatas = [{"source_file": filename, "uploaded_at": time.time()} for _ in batch_chunks]
        
        for chunk in batch_chunks:
            response = ollama.embeddings(model="nomic-embed-text", prompt=chunk)
            batch_embeddings.append(response["embedding"])
            
        collection.add(
            embeddings=batch_embeddings,
            documents=batch_chunks,
            ids=batch_ids,
            metadatas=batch_metadatas
        )

    return {"status": "success", "chunks_indexed": len(chunks), "filename": filename}

# ==========================================
# 3. SCOPED METADATA CHAT QUERY ROUTER
# ==========================================
class ScopedChatRequest(BaseModel):
    question: str
    selected_file: str = ""  # If blank, search across ALL uploaded documents!

@app.post("/api/chat")
async def chat_endpoint(request: ScopedChatRequest):
    if collection.count() == 0:
        return {"answer": "No documents are currently indexed.", "context_used": "Database Empty."}

    query_response = ollama.embeddings(model="nomic-embed-text", prompt=request.question)
    
    # Set up metadata scope filter rules dynamically
    search_filter = {}
    if request.selected_file.strip():
        # Scopes the vector similarity search to only match against specific file tags!
        search_filter = {"source_file": request.selected_file}

    results = collection.query(
        query_embeddings=[query_response["embedding"]], 
        n_results=2,
        where=search_filter if search_filter else None
    )
    
    retrieved_chunks = results['documents'][0] if results['documents'] else []
    if not retrieved_chunks:
        return {"answer": "I cannot find any matches within the specified document boundary scope.", "context_used": "No chunks extracted."}
        
    context = "\n\n".join(retrieved_chunks)
    
    augmented_prompt = f"""
    Answer the question using ONLY the provided context.
    If the context doesn't contain the answer, say 'I cannot find that in the document'.
    
    Context:
    {context}
    
    Question:
    {request.question}
    
    Answer:
    """
    response = ollama.generate(model="gemma4:latest", prompt=augmented_prompt)
    
    return {"answer": response["response"], "context_used": context}