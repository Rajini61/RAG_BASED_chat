"""
tests/test_integration.py — End-to-End API Tests
=================================================
These tests exercise the real flow:
    register -> login -> upload -> extract -> chunk -> embed -> FAISS index
    -> ask question -> retrieve context -> answer -> sources -> history -> delete

The Groq network call is replaced by a fake function so the tests run offline.
The fake function records the prompt, letting us verify that the answer really
was built from the uploaded document (not from general knowledge).
"""

import io

import pytest


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the external LLM call with a deterministic local recorder."""
    calls = []

    def fake_call_llm(prompt):
        calls.append(prompt)
        # A real LLM would read the context and answer. Here we simply confirm
        # that the context arrived, and return a short grounded answer.
        return "The uploaded document provides the answer in the cited source.", len(prompt.split())

    # Set a dummy key so the pipeline takes the LLM path (the real call is mocked).
    monkeypatch.setattr("app.rag.rag_pipeline.settings.GROQ_API_KEY", "test-key")
    monkeypatch.setattr("app.rag.rag_pipeline.call_llm", fake_call_llm)
    return calls


def upload_text(client, headers, filename, content):
    return client.post(
        "/documents/upload",
        headers=headers,
        files={"file": (filename, io.BytesIO(content.encode("utf-8")), "text/plain")},
    )


def test_full_rag_flow(client, auth_headers, fake_llm):
    # 1. Upload a document. FastAPI background tasks finish before the test
    #    client returns, so the document is already processed here.
    upload = upload_text(
        client,
        auth_headers,
        "notes.txt",
        "Project Aurora revenue in 2023 was 45 million dollars. "
        "The project was led by the finance department. "
        "Employees receive annual training in September.",
    )
    assert upload.status_code == 201, upload.text
    document = upload.json()["document"]

    status = client.get(f"/documents/{document['id']}", headers=auth_headers)
    assert status.status_code == 200
    assert status.json()["is_processed"] is True
    assert status.json()["chunk_count"] >= 1

    # 2. Ask a question that is answered by the document.
    response = client.post(
        "/chat/ask",
        headers=auth_headers,
        json={"question": "What was Project Aurora revenue in 2023?"},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["answer"]
    assert data["conversation_id"] > 0
    assert data["sources"], "Expected at least one source reference"
    assert data["sources"][0]["document_name"] == "notes.txt"
    assert data["sources"][0]["page_number"] >= 1
    assert "Aurora" in data["sources"][0]["snippet"]

    # The LLM prompt really contained the retrieved document text.
    assert fake_llm, "The LLM was never called"
    assert "Project Aurora revenue" in fake_llm[-1]
    assert "notes.txt" in fake_llm[-1]

    # 3. Ask an unrelated question. The low-relevance guard should stop the
    #    pipeline before calling the LLM, preventing a made-up answer.
    calls_before = len(fake_llm)
    unrelated = client.post(
        "/chat/ask",
        headers=auth_headers,
        json={"question": "What is the capital of Australia?"},
    )
    assert unrelated.status_code == 200
    assert "could not find" in unrelated.json()["answer"].lower()
    assert unrelated.json()["sources"] == []
    assert len(fake_llm) == calls_before, "LLM should not be called for unrelated questions"

    # 4. Chat history was saved in the database.
    conversations = client.get("/chat/history", headers=auth_headers).json()
    # Both questions are saved honestly in history: one grounded answer and one
    # "not found in documents" answer. They are separate conversations because
    # no conversation_id was supplied for either request.
    assert conversations["total"] == 2
    grounded = next(
        conv for conv in conversations["conversations"]
        if conv["title"].startswith("What was Project Aurora")
    )

    detail = client.get(f"/chat/history/{grounded['id']}", headers=auth_headers).json()
    assert len(detail["messages"]) == 1
    assert detail["messages"][0]["sources"]

    # 5. Dashboard numbers come from the database.
    stats = client.get("/dashboard/stats", headers=auth_headers).json()
    assert stats["total_documents"] == 1
    assert stats["processed_documents"] == 1
    assert stats["total_conversations"] == 2
    assert stats["total_questions"] == 2


def test_multiple_documents_filter_and_delete(client, auth_headers, fake_llm):
    first = upload_text(client, auth_headers, "alpha.txt", "Alpha project uses Python for automation.")
    second = upload_text(client, auth_headers, "beta.txt", "Beta project uses JavaScript for dashboards.")
    assert first.status_code == 201 and second.status_code == 201

    documents = client.get("/documents/", headers=auth_headers).json()
    assert documents["total"] == 2

    beta_id = next(doc["id"] for doc in documents["documents"] if doc["filename"] == "beta.txt")
    response = client.post(
        "/chat/ask",
        headers=auth_headers,
        json={"question": "Which language does Beta use?", "document_ids": [beta_id]},
    )
    assert response.status_code == 200
    assert response.json()["sources"][0]["document_name"] == "beta.txt"

    deleted = client.delete(f"/documents/{beta_id}", headers=auth_headers)
    assert deleted.status_code == 200
    assert client.get(f"/documents/{beta_id}", headers=auth_headers).status_code == 404
    assert client.get("/documents/", headers=auth_headers).json()["total"] == 1


def test_user_data_isolation(client, auth_headers, fake_llm):
    upload = upload_text(client, auth_headers, "private.txt", "The secret code is 7391.")
    document_id = upload.json()["document"]["id"]

    client.post(
        "/chat/ask",
        headers=auth_headers,
        json={"question": "What is the secret code?"},
    )
    conversation_id = client.get("/chat/history", headers=auth_headers).json()["conversations"][0]["id"]

    # A second user registers and logs in, then tries to access user 1's data.
    client.post("/auth/register", json={
        "username": "otheruser", "email": "other@example.com", "password": "password123"
    })
    login = client.post("/auth/login", json={
        "username": "otheruser", "password": "password123"
    })
    other_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    assert client.get(f"/documents/{document_id}", headers=other_headers).status_code == 404
    assert client.delete(f"/documents/{document_id}", headers=other_headers).status_code == 404
    assert client.get(f"/chat/history/{conversation_id}", headers=other_headers).status_code == 404

    # User 2 has no documents, so chat is refused.
    refused = client.post(
        "/chat/ask", headers=other_headers, json={"question": "What is the secret code?"}
    )
    assert refused.status_code == 400
    assert "no processed documents" in refused.json()["detail"].lower()

    # User 1's data is untouched.
    assert client.get(f"/documents/{document_id}", headers=auth_headers).status_code == 200


def test_file_validation(client, auth_headers):
    bad = client.post(
        "/documents/upload",
        headers=auth_headers,
        files={"file": ("malware.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
    )
    assert bad.status_code == 400
