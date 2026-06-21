"""
Vector Retriever — Stage 3 of the RAG pipeline.

WHAT IS FAISS?
--------------
FAISS (Facebook AI Similarity Search) is a library for efficient
similarity search over dense vectors.  In our RAG pipeline:

  1. **Indexing**: When a PDF is uploaded, we add each chunk's embedding
     vector to the FAISS index.
  2. **Querying**: When the user asks a question, we embed the question
     and search the index for the nearest neighbours — these are the
     chunks most semantically relevant to the question.

WHY `IndexFlatL2`?
------------------
`IndexFlatL2` performs exact (brute-force) L2 distance search.  It's
simple and accurate, perfect for small-to-medium collections (up to
~100K vectors).  For millions of vectors you'd switch to an approximate
index like `IndexIVFFlat` or `IndexHNSW`.

THE RETRIEVAL STEP
------------------
Retrieval is the "R" in RAG.  By fetching only the top-k most relevant
chunks (default k=3), we:
  • Keep the LLM prompt short and focused.
  • Reduce hallucination by grounding the answer in real document text.
  • Enable source attribution ("Here's where I found this…").
"""

from __future__ import annotations

import faiss
import numpy as np
from dataclasses import dataclass

from rag.chunker import Chunk


@dataclass
class SearchResult:
    """
    A single retrieval result.

    Attributes
    ----------
    chunk    : The original text chunk.
    score    : L2 distance to the query vector (lower = more similar).
    """
    chunk: Chunk
    score: float


class VectorRetriever:
    """
    Manages a FAISS index and an aligned list of Chunk metadata.

    The index stores only the vectors; the `_chunks` list stores the
    corresponding text and page info at matching positions.
    """

    def __init__(self, dimension: int = 384) -> None:
        """
        Initialise an empty FAISS index.

        Parameters
        ----------
        dimension : Vector dimensionality (384 for MiniLM-L6-v2).
        """
        # IndexFlatL2 = exact L2 distance search, no training needed.
        self.index = faiss.IndexFlatL2(dimension)
        self._chunks: list[Chunk] = []

    @property
    def is_empty(self) -> bool:
        """True if no documents have been indexed yet."""
        return self.index.ntotal == 0

    def add_documents(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        """
        Add document chunks and their embeddings to the index.

        Parameters
        ----------
        chunks     : List of Chunk objects (text + metadata).
        embeddings : Matrix of shape (len(chunks), dimension).

        Returns
        -------
        The total number of vectors now in the index.

        Notes
        -----
        FAISS requires float32 contiguous arrays.  We ensure this here
        to avoid subtle bugs from mixed dtypes.
        """
        assert len(chunks) == embeddings.shape[0], (
            f"Mismatch: {len(chunks)} chunks vs {embeddings.shape[0]} vectors"
        )
        # Ensure correct dtype and memory layout for FAISS.
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(vectors)
        self._chunks.extend(chunks)
        return self.index.ntotal

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[SearchResult]:
        """
        Find the top-k chunks most similar to the query.

        Parameters
        ----------
        query_embedding : 1-D or 2-D array for the query vector.
        top_k           : Number of results to return (default 3).

        Returns
        -------
        List of SearchResult objects sorted by ascending L2 distance
        (i.e., best match first).

        How it works
        ------------
        `index.search` returns two matrices:
          • `distances` — L2 distances for each query × top_k.
          • `indices`   — positions in the flat index for each result.
        We map these indices back to our `_chunks` list to return
        the actual text.
        """
        if self.is_empty:
            return []

        # FAISS expects a 2-D query matrix, even for a single query.
        query_vec = query_embedding.reshape(1, -1).astype(np.float32)
        # Clamp top_k to the number of stored vectors.
        k = min(top_k, self.index.ntotal)

        distances, indices = self.index.search(query_vec, k)

        results: list[SearchResult] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue  # FAISS uses -1 for "no result"
            results.append(SearchResult(chunk=self._chunks[idx], score=float(dist)))

        return results

    def reset(self) -> None:
        """Clear the index and all stored chunks (useful for tests)."""
        self.index.reset()
        self._chunks.clear()


# ---------------------------------------------------------------------------
# Module-level singleton so the index persists across requests.
# In a multi-worker deployment you'd use a shared index (e.g., FAISS
# server, Milvus, or Pinecone), but for a single-process app this works.
# ---------------------------------------------------------------------------
retriever = VectorRetriever(dimension=384)
