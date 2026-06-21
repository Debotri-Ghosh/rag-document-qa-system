import asyncio
import os
import sys

# Ensure backend package can be resolved
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from backend.db.database import init_db

if __name__ == "__main__":
    print("Initializing database...")
    asyncio.run(init_db())
    print("Database tables created successfully!")
