"""
database.py — Database Configuration
======================================
This file sets up our SQLite database using SQLAlchemy ORM.

What is SQLAlchemy?
- SQLAlchemy is a library that lets you work with databases using Python classes
  instead of writing raw SQL queries.
- ORM (Object Relational Mapper) = your Python class ↔ a database table.
- Example: User class → 'users' table in the database.

What is SQLite?
- SQLite is a lightweight database that stores everything in a single file (rag_chatbot.db).
- Perfect for development and small projects — no separate database server needed.
- Later, you could switch to PostgreSQL by just changing DATABASE_URL.

Key components:
- engine: The connection to the database file.
- SessionLocal: A factory that creates database sessions (like opening/closing a connection).
- Base: The parent class all our database models inherit from.
"""

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from app.core.config import settings

# ─── Create Database Engine ───────────────────────────────────────────────────
# The engine is the connection point to the database.
# 'connect_args={"check_same_thread": False}' is required for SQLite when using
# FastAPI (which may access the database from multiple threads simultaneously).
engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False}
)

# ─── Create Session Factory ────────────────────────────────────────────────────
# SessionLocal is a class. Each time you call SessionLocal(), you get a new
# database session — think of it as "opening a connection to the database".
# autocommit=False → we control when to save changes (commit).
# autoflush=False → changes are not automatically sent to the database before each query.
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# ─── Declarative Base ─────────────────────────────────────────────────────────
# All our database model classes (User, Document, etc.) will inherit from Base.
# This is how SQLAlchemy knows which Python classes represent database tables.
Base = declarative_base()


# ─── Dependency Injection Function ─────────────────────────────────────────────
def get_db():
    """
    FastAPI Dependency — Provides a database session to route handlers.
    
    How it works:
        1. Opens a new database session (like opening a database connection).
        2. 'yield' gives the session to the route function.
        3. After the route function finishes, the code after 'yield' runs.
        4. 'finally' guarantees the session is closed even if an error occurs.
    
    Usage in routes:
        @router.get("/items")
        def get_items(db: Session = Depends(get_db)):
            # db is an open, ready-to-use database session
            items = db.query(Item).all()
            return items
    
    This pattern is called "Dependency Injection" — FastAPI automatically
    calls get_db() and passes the result to your route function.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
