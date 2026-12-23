"""
schemas/auth.py — Pydantic Schemas for Authentication
======================================================
Pydantic schemas define the shape of data that comes IN (request) and goes OUT (response).

What is Pydantic?
- Pydantic validates data automatically. If a required field is missing or has the
  wrong type, it returns a helpful error message — no manual validation code needed.
- Think of schemas as "contracts" for your API:
  - Request schema: "This is what the client MUST send"
  - Response schema: "This is what the server will RETURN"

IMPORTANT: Never return the hashed_password field to the client!
The response schemas below deliberately exclude it.
"""

import re

from pydantic import BaseModel, field_validator
from typing import Optional
from datetime import datetime


# ─── Registration Schemas ─────────────────────────────────────────────────────

class UserRegister(BaseModel):
    """
    Data required to register a new user.
    The client sends a POST to /auth/register with this JSON body.
    """
    username: str
    email: str                # Validated by the validator below
    password: str
    full_name: Optional[str] = None

    @field_validator("email")
    @classmethod
    def email_must_be_valid(cls, v: str) -> str:
        """
        Check the email with a small regular expression.

        We use a plain string + validator instead of pydantic's EmailStr so the
        app does not depend on the extra `email-validator` package.
        """
        v = v.strip()
        pattern = r"^[^\s@]+@[^\s@]+\.[^\s@]+$"
        if not re.match(pattern, v):
            raise ValueError("Please enter a valid email address")
        return v

    @field_validator("username")
    @classmethod
    def username_must_be_valid(cls, v: str) -> str:
        """Ensure username is 3-30 chars and only contains allowed characters."""
        v = v.strip()
        if len(v) < 3:
            raise ValueError("Username must be at least 3 characters long")
        if len(v) > 30:
            raise ValueError("Username must be at most 30 characters long")
        if not v.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Username may only contain letters, numbers, hyphens, and underscores")
        return v

    @field_validator("password")
    @classmethod
    def password_must_be_strong(cls, v: str) -> str:
        """Ensure password meets minimum security requirements."""
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters long")
        if len(v.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 bytes long")
        return v


class UserLogin(BaseModel):
    """
    Data required to log in.
    The client sends a POST to /auth/login with this JSON body.
    """
    username: str
    password: str


# ─── Response Schemas ─────────────────────────────────────────────────────────

class UserResponse(BaseModel):
    """
    User data returned to the client. NEVER includes the hashed password.
    """
    id: int
    username: str
    email: str
    full_name: Optional[str] = None
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}
    # from_attributes=True allows Pydantic to read from SQLAlchemy model objects
    # Without this, Pydantic only reads from plain dicts.


class TokenResponse(BaseModel):
    """
    Returned after successful login.
    The client stores this token and includes it in the Authorization header
    for all subsequent requests:
        Authorization: Bearer <access_token>
    """
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class MessageResponse(BaseModel):
    """Generic response for simple success/error messages."""
    message: str
    success: bool = True
