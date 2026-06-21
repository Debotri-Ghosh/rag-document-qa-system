"""
LLM Answer Generator — Stage 4 of the RAG pipeline.

THE "GENERATION" IN RAG
-----------------------
After retrieving the most relevant chunks, we construct a prompt that:
  1. Provides the retrieved chunks as **context**.
  2. Includes the user's **question**.
  3. Instructs the LLM to answer **only** from the given context.

This grounding step is what distinguishes RAG from plain LLM usage:
  • Without RAG, the LLM must rely on its training data and may
    hallucinate facts.
  • With RAG, the LLM acts as a *reading comprehension* engine —
    it synthesises an answer from the actual document text we supply.

We use Groq's ultra-fast inference API with Llama 3.1 for low latency
and zero-cost generation.
"""

from __future__ import annotations

import asyncio
import os
from groq import Groq
from dotenv import load_dotenv

from rag.retriever import SearchResult

# Load environment variables from .env file
load_dotenv()

# ---------------------------------------------------------------------------
# System prompt — the "personality" of our RAG assistant.
# Key instructions:
#   • Only use the provided context to answer.
#   • If the context doesn't contain the answer, say so honestly.
#   • Cite page numbers when possible.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a helpful assistant.
Answer questions using ONLY the provided context.
If the answer is not in the context, say
'I could not find this in the document.'"""


def _build_context_block(results: list[SearchResult]) -> str:
    """
    Format retrieved chunks into a numbered context block for the prompt.

    Each chunk is labelled with its page number so the LLM can cite sources.
    """
    parts: list[str] = []
    for i, r in enumerate(results, start=1):
        parts.append(
            f"[Chunk {i} — Page {r.chunk.page}]\n{r.chunk.text}"
        )
    return "\n\n---\n\n".join(parts)


def get_llm_answer(question: str, context: str) -> str:
    """
    Directly query Groq with the provided context and question.
    Uses Llama 3.1 8B for fast, free inference.
    """
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.1,
        max_tokens=500,
    )

    return response.choices[0].message.content


async def generate_answer(
    question: str,
    results: list[SearchResult],
    model: str = "llama-3.1-8b-instant",
    temperature: float = 0.1,
) -> str:
    """
    Send retrieved context + question to the LLM and return the answer.

    Parameters
    ----------
    question    : The user's natural-language question.
    results     : Retrieved SearchResult objects from the vector store.
    model       : Groq model to use.
    temperature : Lower = more deterministic; 0.1 is good for factual Q&A.

    Returns
    -------
    The LLM's answer as a plain string.
    """
    context_block = _build_context_block(results)
    # Run the synchronous Groq call in a thread so it doesn't
    # block the FastAPI event loop.
    return await asyncio.to_thread(get_llm_answer, question, context_block)
