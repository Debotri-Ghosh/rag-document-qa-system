"""
Text Embedder — Stage 2 of the RAG pipeline.

WHAT ARE EMBEDDINGS?
--------------------
An embedding is a dense, fixed-length vector (e.g., 384 floats) that
captures the *semantic meaning* of a piece of text.  Texts with similar
meanings produce vectors that are close together in this high-dimensional
space, even if they use completely different words.

WHY `all-MiniLM-L6-v2`?
-----------------------
This model from the sentence-transformers library is the go-to choice
for RAG prototypes because it:
  • Is small (~80 MB) and fast — runs on CPU in milliseconds.
  • Produces 384-dimensional vectors — compact for FAISS storage.
  • Achieves strong performance on semantic similarity benchmarks.

In production, you might upgrade to a larger model (e.g., `e5-large-v2`)
or a domain-specific fine-tuned model, but MiniLM is an excellent default.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Model singleton.
# Loading the model is expensive (~1–2 s on first call), so we load it
# once at module level and reuse across all requests.
# ---------------------------------------------------------------------------
_MODEL_NAME = "all-MiniLM-L6-v2"
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the embedding model (singleton pattern)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Convert a list of text strings into a NumPy matrix of embeddings.

    Parameters
    ----------
    texts : List of plain-text strings (e.g., document chunks or a query).

    Returns
    -------
    np.ndarray of shape (len(texts), 384) with float32 values.
    Each row is the embedding vector for the corresponding text.

    Notes
    -----
    - We use `convert_to_numpy=True` for direct FAISS compatibility.
    - `normalize_embeddings=True` maps vectors onto the unit hypersphere,
      which makes cosine similarity equivalent to dot product — useful
      if you later switch from L2 to inner-product search.
    """
    model = _get_model()
    embeddings: np.ndarray = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)


def get_embedding_dimension() -> int:
    """Return the dimensionality of the embedding vectors (384 for MiniLM)."""
    model = _get_model()
    return model.get_sentence_embedding_dimension()
