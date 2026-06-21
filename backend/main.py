"""
FastAPI Application — RAG Document Q&A System.

This is the main entry point that wires together the four RAG stages
(chunk → embed → retrieve → generate) into three HTTP endpoints.

Architecture overview
---------------------
  Client
    │
    ├── POST /upload  →  PDF ──▶ Chunker ──▶ Embedder ──▶ FAISS Index
    │
    ├── POST /ask     →  Question ──▶ Embedder ──▶ Retriever ──▶ LLM ──▶ Answer
    │                                                              │
    │                                                    store in SQLite
    │
    └── GET /history  →  Read past Q&A from SQLite
"""

from __future__ import annotations

import json

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from database import init_db, save_qa, get_history
from rag.chunker import process_pdf
from rag.embedder import embed_texts
from rag.retriever import retriever
from rag.llm import generate_answer

# Create tables immediately on import — guaranteed before any request
init_db()


app = FastAPI(
    title="RAG Document Q&A",
    description="Upload PDFs, ask questions, get AI answers grounded in your documents.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS — allow the React dev server (localhost:5173) to call our API.
# In production, lock this down to your actual frontend domain.
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", 
                   "http://127.0.0.1:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINT 1: POST /upload
# ═══════════════════════════════════════════════════════════════════════════
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Accept a PDF, chunk it, embed it, and add to the FAISS index.

    RAG Pipeline Steps
    ------------------
    1. **Read** the uploaded PDF bytes.
    2. **Chunk** the document into 300-word overlapping segments.
    3. **Embed** each chunk into a 384-dim vector using MiniLM.
    4. **Index** the vectors in FAISS for later retrieval.

    Returns
    -------
    JSON with the filename, number of chunks created, and total
    vectors in the index.
    """
    # Validate file type — only PDFs are supported.
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Step 1: Read raw bytes from the upload.
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Step 2: Chunk the PDF into overlapping segments.
    chunks = process_pdf(pdf_bytes)
    if not chunks:
        raise HTTPException(status_code=400, detail="Could not extract text from PDF.")

    # Step 3: Generate embeddings for all chunks at once (batch operation).
    chunk_texts = [c.text for c in chunks]
    embeddings = embed_texts(chunk_texts)

    # Step 4: Add chunks + embeddings to the FAISS index.
    total = retriever.add_documents(chunks, embeddings)

    return {
        "filename": file.filename,
        "chunks_created": len(chunks),
        "total_indexed": total,
        "message": f"Successfully processed {file.filename} into {len(chunks)} chunks.",
    }


# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINT 2: POST /ask
# ═══════════════════════════════════════════════════════════════════════════
class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    """
    Answer a question using the RAG pipeline.

    RAG Pipeline Steps
    ------------------
    1. **Check** that documents have been indexed.
    2. **Embed** the question into the same vector space as the chunks.
    3. **Retrieve** the top-3 most relevant chunks from FAISS.
    4. **Generate** an answer using the LLM with retrieved context.
    5. **Persist** the Q&A pair to SQLite for history.

    Returns
    -------
    JSON with the answer and the source chunks used.
    """
    try:
        if retriever.is_empty:
            raise HTTPException(
                status_code=400,
                detail="No documents have been uploaded yet. Please upload a PDF first.",
            )

        # Step 2: Embed the question into the same vector space.
        query_embedding = embed_texts([request.question])

        # Step 3: Retrieve the top-3 nearest chunks.
        results = retriever.search(query_embedding[0], top_k=3)

        if not results:
            raise HTTPException(status_code=404, detail="No relevant chunks found.")

        # Step 4: Generate an answer grounded in the retrieved context.
        answer = await generate_answer(request.question, results)

        # Prepare source data for the response and for DB storage.
        sources = [
            {
                "chunk_id": r.chunk.chunk_id,
                "text": r.chunk.text,
                "page": r.chunk.page,
                "score": round(r.score, 4),
            }
            for r in results
        ]

        # Step 5: Persist to SQLite for the history endpoint.
        save_qa(request.question, answer, json.dumps(sources))

        return {
            "question": request.question,
            "answer": answer,
            "sources": sources,
        }
    except HTTPException:
        raise
    except Exception as e:
        # Return error as JSON instead of crashing
        raise HTTPException(status_code=500, detail=f"Backend error: {str(e)}")


# ═══════════════════════════════════════════════════════════════════════════
# ENDPOINT 3: GET /history
# ═══════════════════════════════════════════════════════════════════════════
@app.get("/history")
async def history():
    """
    Return all past Q&A interactions ordered by most recent first.

    This endpoint lets the frontend populate the history sidebar so
    users can review previous questions and answers without re-asking.
    """
    return get_history()


# ---------------------------------------------------------------------------
# Run with: uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
# ---------------------------------------------------------------------------
