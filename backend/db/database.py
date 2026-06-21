"""
Database configuration and async session management for the RAG application.
Uses SQLAlchemy 2.0 async API with SQLite for persistence.
"""

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import select
from backend.db.models import Base, QAHistory
import json

# Use SQLite with asyncio support via aiosqlite
DATABASE_URL = "sqlite+aiosqlite:///./rag_history.db"

engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    future=True,
    connect_args={"check_same_thread": False},
)

AsyncSessionLocal = sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False, future=True
)


async def init_db():
    """Initialize the database by creating all tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("Database initialized!")


async def save_qa(question: str, answer: str, sources: str):
    """Persist a question-answer pair to the database."""
    async with AsyncSessionLocal() as session:
        qa_entry = QAHistory(
            question=question,
            answer=answer,
            sources=sources,
        )
        session.add(qa_entry)
        await session.commit()


async def get_history():
    """Retrieve the last 20 Q&A pairs, ordered by most recent first."""
    async with AsyncSessionLocal() as session:
        stmt = select(QAHistory).order_by(QAHistory.timestamp.desc()).limit(20)
        result = await session.execute(stmt)
        qa_pairs = result.scalars().all()
        
        return [
            {
                "id": qa.id,
                "question": qa.question,
                "answer": qa.answer,
                "sources": json.loads(qa.sources) if isinstance(qa.sources, str) else qa.sources,
                "timestamp": qa.timestamp.isoformat() if qa.timestamp else None,
            }
            for qa in qa_pairs
        ]
