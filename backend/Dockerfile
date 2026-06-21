# =============================================================================
# Dockerfile for the RAG Document Q&A Backend
# =============================================================================
# Multi-stage build: install deps first (cached), then copy source code.
# This means code-only changes don't re-download all packages.
# =============================================================================

FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered output
# so that logs appear in real-time in Docker.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# ---------------------------------------------------------------------------
# Stage 1: Install dependencies (cached unless requirements.txt changes)
# ---------------------------------------------------------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2: Copy application source code
# ---------------------------------------------------------------------------
COPY . /app/backend

# Expose the API port
EXPOSE 8000

# Run the FastAPI app with uvicorn.
# --host 0.0.0.0 binds to all interfaces so Docker port mapping works.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
