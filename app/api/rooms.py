from datetime import datetime, timezone
import logging
import re

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator

from app.api._utils import (
    get_owned_room_or_404,
    normalize_non_empty_text,
    parse_object_id,
)
from app.db.mongodb import get_database
from app.dependencies.auth import get_current_user
from app.llms.groq_llm import get_fast_llm
from app.memory.redis_memory import RedisClient

logger = logging.getLogger(__name__)

router = APIRouter(tags=["rooms"])
redis_client = RedisClient()


class RoomSummary(BaseModel):
    id: str
    name: str


class CreateRoomResponse(BaseModel):
    room_id: str
    name: str


class UpdateRoomRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name cannot be empty")
        return cleaned


class RoomMutationResponse(BaseModel):
    status: str
    room_id: str
    name: str | None = None


class TitleGenRequest(BaseModel):
    max_messages: int = Field(default=6, ge=2, le=20)
    max_words: int = Field(default=8, ge=4, le=12)


class GenerateTitleResponse(BaseModel):
    room_id: str
    title: str
    status: str


@router.get("/", response_model=list[RoomSummary])
async def list_rooms(
    limit: int = Query(default=50, ge=1, le=200),
    user_id: str = Depends(get_current_user),
):
    db = get_database()
    user_object_id = parse_object_id(user_id, "user_id")
    rooms = await (
        db.rooms.find({"user_id": user_object_id})
        .sort([("updated_at", -1), ("created_at", -1)])
        .to_list(length=limit)
    )
    return [
        {"id": str(room["_id"]), "name": room.get("name", "New Chat")}
        for room in rooms
    ]


@router.post(
    "/create_room",
    response_model=CreateRoomResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_room(
    name: str = Query(..., min_length=1, max_length=100),
    user_id: str = Depends(get_current_user),
):
    db = get_database()
    user_object_id = parse_object_id(user_id, "user_id")
    room_name = normalize_non_empty_text(name, "name", 100)

    result = await db.rooms.insert_one(
        {
            "user_id": user_object_id,
            "name": room_name,
            "created_at": datetime.now(timezone.utc),
        }
    )

    return {"room_id": str(result.inserted_id), "name": room_name}


@router.patch("/{room_id}", response_model=RoomMutationResponse)
async def update_room_name(
    room_id: str,
    data: UpdateRoomRequest = Body(...),
    user_id: str = Depends(get_current_user),
):
    db = get_database()
    room_object_id, user_object_id, _ = await get_owned_room_or_404(db, room_id, user_id)

    result = await db.rooms.update_one(
        {
            "_id": room_object_id,
            "user_id": user_object_id,
        },
        {
            "$set": {
                "name": data.name,
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )

    if result.matched_count == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Room not found",
        )

    return {"status": "updated", "room_id": room_id, "name": data.name}


@router.delete("/{room_id}", response_model=RoomMutationResponse)
async def delete_room(
    room_id: str,
    user_id: str = Depends(get_current_user),
):
    db = get_database()
    room_object_id, user_object_id, _ = await get_owned_room_or_404(db, room_id, user_id)

    result = await db.rooms.delete_one(
        {
            "_id": room_object_id,
            "user_id": user_object_id,
        }
    )
    if result.deleted_count == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Room not found",
        )

    await db.messages.delete_many({"room_id": room_object_id})
    await db.users.update_one(
        {"_id": user_object_id, "last_room_id": room_object_id},
        {
            "$unset": {"last_room_id": ""},
            "$set": {"updated_at": datetime.now(timezone.utc)},
        },
    )
    redis_client.clear_history(room_id)

    return {"status": "deleted", "room_id": room_id}


@router.post("/{room_id}/generate_title", response_model=GenerateTitleResponse)
async def generate_room_title(
    room_id: str,
    req: TitleGenRequest = Body(default=TitleGenRequest()),
    user_id: str = Depends(get_current_user),
):
    db = get_database()
    room_object_id, user_object_id, room = await get_owned_room_or_404(
        db, room_id, user_id
    )

    existing_name = (room.get("name") or "").strip()
    docs = await (
        db.messages.find({"room_id": room_object_id})
        .sort("created_at", -1)
        .limit(req.max_messages)
        .to_list(length=req.max_messages)
    )
    docs.reverse()

    if len(docs) < 2:
        return {
            "room_id": room_id,
            "title": existing_name or "New Chat",
            "status": "not_enough_messages",
        }

    lines = []
    for message in docs:
        role = message.get("role", "")
        content = (message.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        lines.append(f"{role}:{content[:160]}")

    mini_history = "\n".join(lines).strip()
    if not mini_history:
        return {
            "room_id": room_id,
            "title": existing_name or "New Chat",
            "status": "empty_history",
        }

    title_prompt = f"""
Generate a short conversation title.
Rules:
- If the conversation is in Nepali, return Nepali title. Otherwise English.
- 4 to {req.max_words} words only.
- No emojis, no quotes, no prefixes like "Title:".

Conversation:
{mini_history}

Title:
""".strip()

    llm = get_fast_llm()
    try:
        response = await llm.ainvoke(title_prompt)
    except Exception as exc:
        logger.exception("Room title generation failed for room_id=%s", room_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Title generation failed",
        ) from exc

    raw_title = response.content
    if not raw_title:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM returned empty title",
        )

    title = " ".join(str(raw_title).split()).strip()
    title = re.sub(
        r"^(title|शीर्षक|answer|उत्तर)\s*:\s*",
        "",
        title,
        flags=re.IGNORECASE,
    )
    title = title[:60].strip()
    if len(title) < 4:
        title = existing_name or "Krishi Chat"

    await db.rooms.update_one(
        {"_id": room_object_id, "user_id": user_object_id},
        {"$set": {"name": title, "updated_at": datetime.now(timezone.utc)}},
    )
    return {"room_id": room_id, "title": title, "status": "updated"}
