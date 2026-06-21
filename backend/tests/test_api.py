"""
Pytest test suite for the RAG Document Q&A API.

These tests exercise the three endpoints end-to-end using httpx's
AsyncClient.  The OpenAI call in the `/ask` endpoint is mocked so
tests run without a real API key.

Test Flow
---------
1. Upload a minimal PDF  →  verify chunks are created.
2. Ask a question         →  verify answer + sources are returned.
3. Check history          →  verify the Q&A pair was persisted.
"""

from __future__ import annotations

import io
import json
from unittest.mock import AsyncMock, patch, MagicMock

import fitz  # PyMuPDF — used to create a test PDF in memory
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from backend.main import app
from backend.db.database import engine
from backend.db.models import Base
from backend.rag.retriever import retriever


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _create_test_pdf(text: str = "") -> bytes:
    """
    Generate a minimal valid PDF with the given text on one page.

    We create PDFs programmatically so tests don't depend on external
    fixture files that could go missing.
    """
    if not text:
        text = (
            "Retrieval-Augmented Generation (RAG) is a technique that combines "
            "information retrieval with text generation. It works by first "
            "retrieving relevant documents from a knowledge base, then using "
            "those documents as context for a language model to generate "
            "accurate, grounded answers. RAG reduces hallucination by anchoring "
            "the model's output in real data. This approach is widely used in "
            "enterprise Q&A systems, customer support bots, and research "
            "assistants. The key components are: a document chunker, an "
            "embedding model, a vector store, and a large language model. "
            "Together they form a pipeline that turns unstructured documents "
            "into a searchable knowledge base."
        )
    doc = fitz.open()  # new empty PDF
    page = doc.new_page()
    # Insert the text at position (72, 72) — 1 inch from top-left.
    page.insert_text((72, 72), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest_asyncio.fixture(autouse=True)
async def setup_and_teardown():
    """
    Create a fresh database and clear the FAISS index before each test.
    This ensures tests are independent and deterministic.
    """
    # Create tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Clear vector index
    retriever.reset()

    yield

    # Drop tables after test
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture
async def client():
    """Provide an async HTTP client bound to our FastAPI app."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ---------------------------------------------------------------------------
# Test 1: POST /upload
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upload_pdf(client: AsyncClient):
    """Uploading a valid PDF should chunk and index the document."""
    pdf_bytes = _create_test_pdf()

    response = await client.post(
        "/upload",
        files={"file": ("test_document.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "test_document.pdf"
    assert data["chunks_created"] > 0
    assert data["total_indexed"] > 0
    assert "Successfully processed" in data["message"]


@pytest.mark.asyncio
async def test_upload_non_pdf(client: AsyncClient):
    """Uploading a non-PDF file should return a 400 error."""
    response = await client.post(
        "/upload",
        files={"file": ("notes.txt", io.BytesIO(b"hello world"), "text/plain")},
    )

    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


# ---------------------------------------------------------------------------
# Test 2: POST /ask
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ask_question(client: AsyncClient):
    """
    After uploading a PDF, asking a question should return an answer
    and source chunks.

    We mock the generate_answer call to avoid needing a real API key.
    """
    # First, upload a document so the index has content.
    pdf_bytes = _create_test_pdf()
    await client.post(
        "/upload",
        files={"file": ("test.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )

    with patch("backend.main.generate_answer", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = "RAG combines retrieval with generation."

        response = await client.post(
            "/ask",
            json={"question": "What is RAG?"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["question"] == "What is RAG?"
    assert len(data["answer"]) > 0
    assert len(data["sources"]) > 0
    # Each source should have text, page, and score.
    for source in data["sources"]:
        assert "text" in source
        assert "page" in source
        assert "score" in source


@pytest.mark.asyncio
async def test_ask_without_upload(client: AsyncClient):
    """Asking a question before uploading any document should return 400."""
    response = await client.post(
        "/ask",
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 400
    assert "No documents" in response.json()["detail"]


# ---------------------------------------------------------------------------
# Test 3: GET /history
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_history(client: AsyncClient):
    """
    After a successful /ask, the Q&A should appear in /history.
    """
    # Upload a document.
    pdf_bytes = _create_test_pdf()
    await client.post(
        "/upload",
        files={"file": ("test.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )

    with patch("backend.main.generate_answer", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = "RAG is great."
        await client.post("/ask", json={"question": "Tell me about RAG"})

    # Now check history.
    response = await client.get("/history")
    assert response.status_code == 200
    history = response.json()
    assert len(history) >= 1

    latest = history[0]
    assert latest["question"] == "Tell me about RAG"
    assert latest["answer"] == "RAG is great."
    assert isinstance(latest["sources"], list)
    assert "timestamp" in latest


@pytest.mark.asyncio
async def test_history_empty(client: AsyncClient):
    """History should return an empty list when no questions have been asked."""
    response = await client.get("/history")
    assert response.status_code == 200
    assert response.json() == []
