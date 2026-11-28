import logging

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from pymongo.errors import DuplicateKeyError

from app.core.security import (
    create_access_token,
    create_refresh_token,
    hash_password,
    verify_password,
)
from app.dependencies.auth import get_current_user
from app.db.mongodb import get_database
from app.schemas.auth import LoginRequest, RegisterRequest

logger = logging.getLogger(__name__)

router = APIRouter(tags=["auth"])

MIN_PASSWORD_LENGTH = 8


class RegisterResponse(BaseModel):
    id: str


class LoginResponse(BaseModel):
    id: str
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    last_room_id: str | None = None


class LogoutRequest(BaseModel):
    refresh_token: str | None = None


class LogoutResponse(BaseModel):
    message: str
    revoked_sessions: int


@router.post(
    "/register",
    response_model=RegisterResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register(payload: RegisterRequest):
    email = payload.email.lower().strip()
    password = payload.password

    if len(password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Password must be at least {MIN_PASSWORD_LENGTH} characters long",
        )

    db = get_database()

    if await db.users.find_one({"email": email}):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="User already exists",
        )

    try:
        password_hash = hash_password(password)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    try:
        result = await db.users.insert_one(
            {
                "email": email,
                "password_hash": password_hash,
            }
        )
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="User already exists",
        ) from exc
    except Exception as exc:
        logger.exception("User registration failed for %s", email)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to register user",
        ) from exc

    return {"id": str(result.inserted_id)}


@router.post("/login", response_model=LoginResponse)
async def login(payload: LoginRequest):
    email = payload.email.lower().strip()
    password = payload.password

    db = get_database()

    user = await db.users.find_one({"email": email})
    password_valid = False
    if user:
        try:
            password_valid = verify_password(password, user["password_hash"])
        except Exception:
            logger.warning("Password verification failed for %s", email, exc_info=True)

    if not user or not password_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )

    access_token = create_access_token({"user_id": str(user["_id"])})
    refresh_token = create_refresh_token({"user_id": str(user["_id"])})

    try:
        await db.refresh_tokens.insert_one(
            {
                "user_id": user["_id"],
                "token": refresh_token,
            }
        )
    except Exception as exc:
        logger.exception("Failed to persist refresh token for %s", email)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create login session",
        ) from exc

    last_room = user.get("last_room_id")
    return {
        "id": str(user["_id"]),
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "last_room_id": str(last_room) if last_room else None,
    }


@router.post("/logout", response_model=LogoutResponse)
async def logout(
    payload: LogoutRequest | None = None,
    current_user: str = Depends(get_current_user),
):
    db = get_database()

    try:
        user_id = ObjectId(current_user)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid user session",
        ) from exc

    delete_query = {"user_id": user_id}
    if payload and payload.refresh_token:
        delete_query["token"] = payload.refresh_token

    try:
        result = await db.refresh_tokens.delete_many(delete_query)
    except Exception as exc:
        logger.exception("Failed to logout user %s", current_user)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to logout user",
        ) from exc

    return {
        "message": "Logged out successfully",
        "revoked_sessions": result.deleted_count,
    }
