import os
import shutil
import chromadb
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import ollama
from pypdf import PdfReader

app = FastAPI(title="DocSync Premium Dynamic Backend Engine")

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

def chunk_text_with_overlap(text, chunk_size=1000, chunk_overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += (chunk_size - chunk_overlap)
    return [c for c in chunks if c]

# ==========================================
# DYNAMIC UPLOAD AND RE-INDEXING ENDPOINT
# ==========================================
@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    
    if ext not in [".pdf", ".txt"]:
        raise HTTPException(status_code=400, detail="Invalid format.")
    
    target_path = "document.pdf" if ext == ".pdf" else "knowledge.txt"
    with open(target_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    raw_text = ""
    if ext == ".pdf":
        reader = PdfReader(target_path)
        # Process pages efficiently
        for page in reader.pages:
            text = page.extract_text()
            if text:
                raw_text += text + "\n"
    else:
        with open(target_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="No readable text found.")

    # Optimized Chunk Size for faster local parsing
    chunks = chunk_text_with_overlap(raw_text, chunk_size=700, chunk_overlap=100)

    global collection
    try:
        chroma_client.delete_collection(name="document_chunks")
    except Exception:
        pass
    collection = chroma_client.get_or_create_collection(name="document_chunks")

    # --- OPTIMIZED BATCHED HYDRATION ---
    print(f"Ingesting {len(chunks)} chunks...")
    
    # Process in batches of 25 to reduce system call overhead
    BATCH_SIZE = 25
    for i in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[i:i + BATCH_SIZE]
        batch_ids = [f"chunk_{j}" for j in range(i, i + len(batch_chunks))]
        batch_embeddings = []
        
        for chunk in batch_chunks:
            # Local embedding request
            response = ollama.embeddings(model="nomic-embed-text", prompt=chunk)
            batch_embeddings.append(response["embedding"])
            
        # Add the whole batch to ChromaDB at once
        collection.add(
            embeddings=batch_embeddings,
            documents=batch_chunks,
            ids=batch_ids
        )
        print(f"Indexed batch {i // BATCH_SIZE + 1}...")

    return {"status": "success", "chunks_indexed": len(chunks), "filename": filename}
# ==========================================
# CORE QUERY CHAT ROUTER
# ==========================================
class ChatRequest(BaseModel):
    question: str

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    if collection.count() == 0:
        return {
            "answer": "No documents are currently indexed in my memory buffer. Please upload a document via the panel first.",
            "context_used": "Database Empty."
        }

    query_response = ollama.embeddings(model="nomic-embed-text", prompt=request.question)
    results = collection.query(query_embeddings=[query_response["embedding"]], n_results=2)
    
    retrieved_chunks = results['documents'][0]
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