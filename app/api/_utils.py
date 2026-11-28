from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bson import ObjectId
from fastapi import HTTPException, status


def parse_object_id(value: str, field_name: str) -> ObjectId:
    try:
        return ObjectId(value)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {field_name}",
        ) from exc


async def get_owned_room_or_404(db, room_id: str, user_id: str):
    room_object_id = parse_object_id(room_id, "room_id")
    user_object_id = parse_object_id(user_id, "user_id")

    room = await db.rooms.find_one({"_id": room_object_id, "user_id": user_object_id})
    if not room:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Room not found",
        )

    return room_object_id, user_object_id, room


def normalize_timestamp(value: Any) -> str | None:
    if value is None:
        return None

    if isinstance(value, datetime):
        timestamp = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return timestamp.astimezone(timezone.utc).isoformat()

    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()

    if isinstance(value, str):
        try:
            return datetime.fromtimestamp(int(value), tz=timezone.utc).isoformat()
        except ValueError:
            return value

    return str(value)


def sanitize_filename(filename: str | None) -> str:
    cleaned = Path(filename or "").name.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is missing a valid filename",
        )
    return cleaned


def normalize_non_empty_text(value: str, field_name: str, max_length: int) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"{field_name} cannot be empty",
        )
    return cleaned[:max_length]
