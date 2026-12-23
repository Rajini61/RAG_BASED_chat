"""
security.py — Authentication & Security Utilities
=================================================
This file handles:
1. Password hashing  — converting plain-text passwords to safe hashed versions
2. JWT token creation — generating login tokens that prove identity
3. JWT token verification — checking if a token is valid

Why do we hash passwords?
- Never store plain-text passwords in a database!
- If the database is ever hacked, hashed passwords cannot be reversed.
- bcrypt is intentionally slow, which makes brute-force attacks impractical.

What is JWT (JSON Web Token)?
- After login, the server gives the user a JWT token (like a temporary ID card).
- The user sends this token with every API request to prove who they are.
- The token contains the user's ID and an expiry time.
- It is SIGNED with a secret key — tampering with it makes it invalid.
- The server verifies the signature without needing to look up a session in the database.

Note on libraries:
- We call `bcrypt` directly instead of going through `passlib`. Newer bcrypt
  releases (5.x) removed an internal attribute that older passlib versions
  expect, so the combination fails at runtime. Calling bcrypt directly is
  simpler and works with both old and new versions.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
from jose import JWTError, jwt

from app.core.config import settings

# bcrypt can only use the first 72 bytes of a password. We reject longer
# passwords instead of silently ignoring the extra characters.
MAX_PASSWORD_BYTES = 72


def _password_to_bytes(plain_password: str) -> bytes:
    """Encode a password and make sure it fits bcrypt's 72-byte limit."""
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > MAX_PASSWORD_BYTES:
        raise ValueError(
            f"Password must be at most {MAX_PASSWORD_BYTES} bytes long."
        )
    return password_bytes


# ─── Password Hashing ────────────────────────────────────────────────────────

def hash_password(plain_password: str) -> str:
    """
    Takes a plain-text password and returns its bcrypt hash.

    Example:
        hash_password("mypassword123")
        → "$2b$12$rOWuR6yqCe3Ls/Gf9DkV.e7K..."  (a 60-char hash)

    This hash is what we store in the database.
    """
    return bcrypt.hashpw(
        _password_to_bytes(plain_password),
        bcrypt.gensalt(rounds=12),
    ).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Checks if a plain-text password matches a stored hash.

    Returns True if they match, False otherwise.
    We never "decode" the hash — bcrypt compares it in constant time.
    """
    try:
        return bcrypt.checkpw(
            _password_to_bytes(plain_password),
            hashed_password.encode("utf-8"),
        )
    except (ValueError, TypeError):
        # Too-long password or a malformed stored hash.
        return False


# ─── JWT Token Generation ─────────────────────────────────────────────────────

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    Creates a JWT access token containing the given data.

    How JWT works:
        1. We put the user's info (like user_id) in a 'payload' dictionary.
        2. We add an expiry time ('exp') so the token becomes invalid after a while.
        3. We sign the payload with our SECRET_KEY using the ALGORITHM.
        4. The result is a compact string like: "eyJhbGciOiJIUzI1NiJ9.eyJ..."

    Args:
        data: Dictionary containing claims to include in the token (e.g., {"sub": "user_id"})
        expires_delta: How long the token should be valid. Defaults to settings value.

    Returns:
        A JWT token string.
    """
    to_encode = data.copy()

    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(
            minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES
        )

    # 'exp' is a standard JWT claim — it tells when the token expires
    to_encode.update({"exp": expire})

    # jwt.encode() signs the data with our secret key
    encoded_jwt = jwt.encode(
        to_encode,
        settings.SECRET_KEY,
        algorithm=settings.ALGORITHM
    )
    return encoded_jwt


def decode_access_token(token: str) -> Optional[dict]:
    """
    Decodes and verifies a JWT token.

    What this does:
        1. Checks the token's signature (is it really from our server?).
        2. Checks if the token has expired.
        3. If valid, returns the payload (the data we stored in the token).
        4. If invalid or expired, returns None.

    Args:
        token: The JWT string received from the frontend.

    Returns:
        The decoded payload dict if valid, None if invalid/expired.
    """
    try:
        payload = jwt.decode(
            token,
            settings.SECRET_KEY,
            algorithms=[settings.ALGORITHM]
        )
        return payload
    except JWTError:
        # Token is invalid (tampered) or expired
        return None
