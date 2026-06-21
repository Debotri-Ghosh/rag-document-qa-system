"""
Document Chunker — Stage 1 of the RAG pipeline.

WHY CHUNKING MATTERS IN RAG
----------------------------
Large Language Models have limited context windows, and embedding models
produce better representations for shorter, focused text.  Chunking breaks
a long document into bite-sized segments so that:

  1. Each segment can be independently embedded into a dense vector.
  2. Only the most *relevant* segments are retrieved for a given query,
     keeping the LLM prompt concise and on-topic.
  3. We can cite specific parts of the document ("source chunks") in the
     answer, improving trust and verifiability.

OVERLAPPING WINDOWS
-------------------
We use a 50-word overlap between consecutive chunks.  Without overlap,
important sentences that straddle a chunk boundary would be split and
lost.  The overlap ensures continuity — a concept introduced at the end
of one chunk is repeated at the start of the next.
"""

from __future__ import annotations

import fitz  # PyMuPDF — fast, pure-Python PDF parser
from dataclasses import dataclass


@dataclass
class Chunk:
    """
    A single text segment extracted from a document.

    Attributes
    ----------
    text     : The chunk's text content.
    page     : 1-based page number where the chunk *starts*.
    chunk_id : Sequential index within the document (0-based).
    """
    text: str
    page: int
    chunk_id: int


def extract_text_from_pdf(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """
    Extract text from a PDF file, page by page.

    Parameters
    ----------
    pdf_bytes : Raw bytes of the uploaded PDF file.

    Returns
    -------
    List of (page_number, page_text) tuples.  Page numbers are 1-based
    to match how users think about page references.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():  # skip blank pages
            pages.append((page_num, text))
    doc.close()
    return pages


def chunk_text(
    pages: list[tuple[int, str]],
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[Chunk]:
    """
    Split page text into overlapping word-level chunks.

    Algorithm
    ---------
    1. Concatenate all pages into a single word list while tracking which
       page each word came from.
    2. Slide a window of `chunk_size` words across the list, advancing by
       `chunk_size - overlap` words each step.
    3. Each window becomes a Chunk with the page number of its first word.

    Parameters
    ----------
    pages      : Output of `extract_text_from_pdf`.
    chunk_size : Number of words per chunk (default 300).
    overlap    : Number of words shared between consecutive chunks (default 50).

    Returns
    -------
    List of Chunk objects ready for embedding.
    """
    # Build a flat list of (word, page_number) pairs.
    word_page_pairs: list[tuple[str, int]] = []
    for page_num, text in pages:
        words = text.split()
        word_page_pairs.extend((w, page_num) for w in words)

    if not word_page_pairs:
        return []

    chunks: list[Chunk] = []
    step = max(chunk_size - overlap, 1)  # stride between chunk starts

    for i in range(0, len(word_page_pairs), step):
        window = word_page_pairs[i : i + chunk_size]
        chunk_text_str = " ".join(w for w, _ in window)
        # The page number is taken from the *first* word in the window.
        start_page = window[0][1]
        chunks.append(Chunk(text=chunk_text_str, page=start_page, chunk_id=len(chunks)))

    return chunks


def process_pdf(pdf_bytes: bytes) -> list[Chunk]:
    """
    End-to-end convenience function: PDF bytes → list of Chunks.

    This is the public API called by the `/upload` endpoint.
    """
    pages = extract_text_from_pdf(pdf_bytes)
    return chunk_text(pages)
