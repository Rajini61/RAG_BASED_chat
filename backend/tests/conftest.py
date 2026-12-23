"""
Shared pytest fixtures for the backend test suite.

The tests use:
- a temporary SQLite database (never your real rag_chatbot.db)
- a temporary uploads folder and vector-store folder
- the deterministic local embedding backend (no model download required)

Run from the backend folder:
    pytest tests/ -v
"""

import os
import tempfile

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.db.database as database_module
from app.core.config import settings
from app.db.database import Base, get_db
from app.main import app
from app.rag.embeddings import clear_embedding_cache


@pytest.fixture(scope="session")
def test_directory():
    """One temporary directory shared by the whole test session."""
    with tempfile.TemporaryDirectory(prefix="rag_chatbot_tests_") as directory:
        yield directory


@pytest.fixture(autouse=True)
def configure_test_environment(test_directory, monkeypatch):
    """
    Before every test: point the app at temporary storage and a test database.
    After every test: drop the test tables again.
    """
    db_path = os.path.join(test_directory, "test_rag_chatbot.db")
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    test_session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        session = test_session()
        try:
            yield session
        finally:
            session.close()

    # Background document processing creates its own session. Point it at the
    # test database too, otherwise it would look in the production database.
    monkeypatch.setattr(database_module, "SessionLocal", test_session)
    monkeypatch.setattr(settings, "UPLOAD_DIR", os.path.join(test_directory, "uploads"))
    monkeypatch.setattr(
        settings, "VECTOR_STORE_DIR", os.path.join(test_directory, "vector_stores")
    )
    monkeypatch.setattr(settings, "EMBEDDING_BACKEND", "hashing")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    clear_embedding_cache()

    app.dependency_overrides[get_db] = override_get_db
    Base.metadata.create_all(bind=engine)

    yield

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    # Close pooled SQLite connections so Windows can delete the temp database.
    engine.dispose()
    clear_embedding_cache()


@pytest.fixture
def client():
    """FastAPI test client (no real network server needed)."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def auth_headers(client):
    """Register + login a test user and return ready-to-use auth headers."""
    response = client.post("/auth/register", json={
        "username": "testuser",
        "email": "test@example.com",
        "password": "password123",
        "full_name": "Test User",
    })
    assert response.status_code == 201

    login = client.post("/auth/login", json={
        "username": "testuser",
        "password": "password123",
    })
    assert login.status_code == 200
    token = login.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
