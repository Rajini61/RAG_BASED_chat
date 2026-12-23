"""
api/auth.py — Authentication Route Handlers
============================================
Defines the HTTP endpoints for user registration and login.

Routes:
  POST /auth/register  — Create a new account
  POST /auth/login     — Log in and get a JWT token
  GET  /auth/me        — Get current user info (requires login)
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import User
from app.schemas.auth import UserRegister, UserLogin, UserResponse, TokenResponse, MessageResponse
from app.services.auth_service import (
    register_user,
    authenticate_user,
    get_current_user
)
from app.core.security import create_access_token

# APIRouter is like a mini-FastAPI that handles a group of related routes.
# prefix="/auth" means all routes here start with /auth
# tags=["Authentication"] groups them in the Swagger docs UI
router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=MessageResponse, status_code=status.HTTP_201_CREATED)
def register(user_data: UserRegister, db: Session = Depends(get_db)):
    """
    Register a new user account.
    
    Request body:
        {
            "username": "johndoe",
            "email": "john@example.com",
            "password": "securepass123",
            "full_name": "John Doe"      ← optional
        }
    
    Response (201 Created):
        {
            "message": "Account created successfully!...",
            "success": true
        }
    
    Errors:
        400 Bad Request — if username or email already exists
        422 Unprocessable Entity — if request data fails validation
    """
    register_user(
        db=db,
        username=user_data.username,
        email=user_data.email,
        password=user_data.password,
        full_name=user_data.full_name
    )

    return MessageResponse(
        message=f"Account created successfully! Welcome, {user_data.username}! You can now log in.",
        success=True
    )


@router.post("/login", response_model=TokenResponse)
def login(credentials: UserLogin, db: Session = Depends(get_db)):
    """
    Log in and receive a JWT access token.
    
    Request body:
        {
            "username": "johndoe",
            "password": "securepass123"
        }
    
    Response (200 OK):
        {
            "access_token": "eyJhbGciOiJIUzI1NiJ9...",
            "token_type": "bearer",
            "user": {
                "id": 1,
                "username": "johndoe",
                "email": "john@example.com",
                ...
            }
        }
    
    Errors:
        401 Unauthorized — if credentials are wrong
    
    The frontend should store the access_token and include it in all
    subsequent requests as: Authorization: Bearer <access_token>
    """
    user = authenticate_user(db, credentials.username, credentials.password)

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password. Please try again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Create a JWT token with the user's ID
    # 'sub' (subject) is the standard JWT claim for the entity the token is about
    access_token = create_access_token(data={"sub": str(user.id)})

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        user=UserResponse.model_validate(user)
    )


@router.get("/me", response_model=UserResponse)
def get_me(current_user: User = Depends(get_current_user)):
    """
    Returns the currently authenticated user's profile.
    
    This endpoint is PROTECTED — requires a valid JWT in the Authorization header.
    
    Headers:
        Authorization: Bearer <access_token>
    
    Response (200 OK):
        {
            "id": 1,
            "username": "johndoe",
            "email": "john@example.com",
            "full_name": "John Doe",
            "is_active": true,
            "created_at": "2024-01-15T10:30:00"
        }
    
    Errors:
        401 Unauthorized — if token is missing, invalid, or expired
    
    Use case: The frontend calls this after page load to check if
    the stored token is still valid and get the user's info.
    """
    return UserResponse.model_validate(current_user)
