"""
tests/test_auth.py — Authentication Tests
=========================================
Tests for password hashing, JWT tokens, registration, login and protection.

Run from the backend folder:
    pytest tests/test_auth.py -v
"""

from app.core.security import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token,
)


# ─── Password hashing & JWT ───────────────────────────────────────────────────

def test_password_hashing():
    """Passwords are hashed and can be verified, but never stored in plain text."""
    plain = "mySecurePassword123"
    hashed = hash_password(plain)

    assert hashed != plain
    assert hashed.startswith("$2")
    assert verify_password(plain, hashed) is True
    assert verify_password("wrongpassword", hashed) is False


def test_jwt_token_creation_and_decoding():
    token = create_access_token({"sub": "123"})
    assert isinstance(token, str)
    payload = decode_access_token(token)
    assert payload is not None
    assert payload["sub"] == "123"


def test_invalid_jwt_token():
    assert decode_access_token("this.is.not.a.valid.jwt.token") is None


# ─── Registration ─────────────────────────────────────────────────────────────

def test_register_new_user(client):
    response = client.post("/auth/register", json={
        "username": "newuser",
        "email": "new@example.com",
        "password": "password123",
        "full_name": "New User",
    })
    assert response.status_code == 201
    assert response.json()["success"] is True
    assert "newuser" in response.json()["message"]


def test_register_duplicate_username(client):
    payload = {"username": "sameuser", "email": "one@example.com", "password": "password123"}
    assert client.post("/auth/register", json=payload).status_code == 201

    payload["email"] = "two@example.com"
    response = client.post("/auth/register", json=payload)
    assert response.status_code == 400
    assert "Username already registered" in response.json()["detail"]


def test_register_duplicate_email(client):
    client.post("/auth/register", json={
        "username": "user1", "email": "same@example.com", "password": "password123"
    })
    response = client.post("/auth/register", json={
        "username": "user2", "email": "same@example.com", "password": "password123"
    })
    assert response.status_code == 400
    assert "Email already registered" in response.json()["detail"]


def test_register_validation(client):
    """Short usernames, bad emails and weak passwords are rejected."""
    bad_requests = [
        {"username": "ab", "email": "a@b.com", "password": "password123"},
        {"username": "validuser", "email": "not-an-email", "password": "password123"},
        {"username": "validuser", "email": "a@b.com", "password": "short"},
    ]
    for payload in bad_requests:
        assert client.post("/auth/register", json=payload).status_code == 422


# ─── Login & protected routes ─────────────────────────────────────────────────

def test_login_success(client):
    client.post("/auth/register", json={
        "username": "loginuser", "email": "login@example.com", "password": "password123"
    })
    response = client.post("/auth/login", json={
        "username": "loginuser", "password": "password123"
    })
    assert response.status_code == 200
    data = response.json()
    assert data["token_type"] == "bearer"
    assert data["user"]["username"] == "loginuser"
    assert "password" not in data["user"]
    assert "hashed_password" not in data["user"]


def test_login_wrong_password_and_unknown_user(client):
    client.post("/auth/register", json={
        "username": "loginuser", "email": "login@example.com", "password": "password123"
    })
    assert client.post("/auth/login", json={
        "username": "loginuser", "password": "wrongpassword"
    }).status_code == 401
    assert client.post("/auth/login", json={
        "username": "ghost", "password": "password123"
    }).status_code == 401


def test_protected_route(client, auth_headers):
    response = client.get("/auth/me", headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["username"] == "testuser"

    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", headers={"Authorization": "Bearer bad.token"}).status_code == 401
