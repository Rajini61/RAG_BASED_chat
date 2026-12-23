"""
services/auth_service.py — Authentication Business Logic
=========================================================
This file contains the BUSINESS LOGIC for authentication.

What is a service?
- A service handles the "real work" that an API route delegates to.
- Routes just receive HTTP requests and call service functions.
- This separation keeps routes clean and makes code easier to test.

The auth dependency (get_current_user) is also here.
It is injected into protected routes to verify the user's JWT token.
"""

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
from typing import Optional

from app.db.database import get_db
from app.db.models import User
from app.core.security import hash_password, verify_password, decode_access_token
from app.core.config import settings

# OAuth2PasswordBearer tells FastAPI that tokens come from the Authorization header.
# When a request hits a protected endpoint, FastAPI extracts the Bearer token.
# tokenUrl="/auth/login" is used for the interactive Swagger UI documentation.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


def get_user_by_username(db: Session, username: str) -> Optional[User]:
    """
    Retrieves a user from the database by their username.
    Returns None if no user is found with that username.
    """
    return db.query(User).filter(User.username == username).first()


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    """
    Retrieves a user from the database by their email address.
    """
    return db.query(User).filter(User.email == email).first()


def get_user_by_id(db: Session, user_id: int) -> Optional[User]:
    """
    Retrieves a user from the database by their ID.
    """
    return db.query(User).filter(User.id == user_id).first()


def register_user(db: Session, username: str, email: str, password: str, full_name: Optional[str] = None) -> User:
    """
    Creates a new user account.
    
    Steps:
    1. Check if username already exists → raise error if it does
    2. Check if email already exists → raise error if it does
    3. Hash the password (never store plain text!)
    4. Create and save the User record to the database
    
    Args:
        db: Database session
        username: Chosen username
        email: User's email address
        password: Plain-text password (will be hashed before storing)
        full_name: Optional display name
    
    Returns:
        The newly created User object
    
    Raises:
        HTTPException 400: If username or email already exists
    """
    # Step 1: Check for duplicate username
    if get_user_by_username(db, username):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered. Please choose a different username."
        )

    # Step 2: Check for duplicate email
    if get_user_by_email(db, email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered. Please use a different email or login."
        )

    # Step 3: Hash the password
    hashed = hash_password(password)

    # Step 4: Create the User record
    db_user = User(
        username=username,
        email=email,
        hashed_password=hashed,
        full_name=full_name
    )
    db.add(db_user)         # Stage the new user for saving
    db.commit()             # Save to database
    db.refresh(db_user)     # Refresh to get auto-generated fields (like id, created_at)

    return db_user


def authenticate_user(db: Session, identifier: str, password: str) -> Optional[User]:
    """
    Verifies a user's credentials.

    The identifier can be either a username or an email address. This makes
    sign-in less error-prone for users who remember their email but not the
    exact username they chose.

    Steps:
    1. Find the user by username, then by email
    2. Verify the provided password against the stored hash
    3. Return the user if valid, None otherwise

    Returns:
        The User object if credentials are correct, None if login fails.
    """
    identifier = identifier.strip()
    user = get_user_by_username(db, identifier)
    if not user and "@" in identifier:
        user = get_user_by_email(db, identifier.lower())
    if not user:
        # Also try case-insensitive email lookup for convenience.
        user = get_user_by_email(db, identifier)
    if not user:
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user


# ─── Current User Dependency ───────────────────────────────────────────────────

def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db)
) -> User:
    """
    FastAPI Dependency — Extracts and verifies the current user from the JWT token.
    
    This function is used to PROTECT routes. Any route that requires login
    adds this as a dependency:
        @router.get("/protected")
        def protected_route(current_user: User = Depends(get_current_user)):
            ...
    
    How it works:
    1. FastAPI extracts the token from "Authorization: Bearer <token>" header.
    2. We decode and verify the token.
    3. We extract the user_id ('sub' claim) from the token.
    4. We look up the user in the database.
    5. If everything is valid, the user object is passed to the route function.
    6. If anything fails, a 401 Unauthorized error is returned.
    
    Args:
        token: JWT token automatically extracted from the Authorization header.
        db: Database session.
    
    Returns:
        The authenticated User object.
    
    Raises:
        HTTPException 401: If token is invalid, expired, or user not found.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials. Please log in again.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    # Decode the JWT token
    payload = decode_access_token(token)
    if payload is None:
        raise credentials_exception

    # Extract user_id from the token's 'sub' (subject) claim
    user_id_str: Optional[str] = payload.get("sub")
    if user_id_str is None:
        raise credentials_exception

    try:
        user_id = int(user_id_str)
    except (ValueError, TypeError):
        raise credentials_exception

    # Look up the user in the database
    user = get_user_by_id(db, user_id)
    if user is None:
        raise credentials_exception

    # Check if the account is active
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account has been deactivated. Please contact support."
        )

    return user
