"""
ORM models for the RAG Document Q&A System.

In a RAG application, we persist every question-answer pair so users can
review past interactions. The `sources` column stores the retrieved chunks
as a JSON string, enabling full traceability back to the original document
segments that informed each answer.
"""

from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Text, DateTime
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base class for all ORM models — uses the new SQLAlchemy 2.0 style."""
    pass


class QAHistory(Base):
    """
    Stores each Q&A interaction.

    Columns
    -------
    id        : Auto-increment primary key.
    question  : The user's natural-language question.
    answer    : The LLM-generated answer grounded in retrieved context.
    sources   : JSON-serialised list of source chunks that were used as
                context for the answer.  Keeping these lets the UI show
                "evidence cards" so users can verify the answer.
    timestamp : UTC timestamp of when the interaction occurred.
    """
    __tablename__ = "qa_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    question = Column(String(2000), nullable=False)
    answer = Column(Text, nullable=False)
    sources = Column(Text, nullable=False)           # JSON string of chunks
    timestamp = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<QAHistory(id={self.id}, question={self.question[:40]!r}…)>"
