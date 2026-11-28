import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field, field_validator

from app.api._utils import get_owned_room_or_404, normalize_timestamp, parse_object_id
from app.db.mongodb import get_database
from app.dependencies.auth import get_current_user
from app.memory.redis_memory import RedisClient
from app.services.chat_service import ChatService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    room_id: str = Field(min_length=24, max_length=24)
    message: str = Field(min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message cannot be empty")
        return cleaned


class Source(BaseModel):
    source: str
    page: int | None = None


class ChatResponse(BaseModel):
    room_id: str
    answer: str
    sources: list[Source]
    timestamp: str
    used_web_search: bool = False
    ingested_to_qdrant: bool = False
    quality_score: float = 0.0
    total_docs: int = 0


class ChatHistoryMessage(BaseModel):
    role: str
    content: str
    timestamp: str | None = None


class ClearHistoryResponse(BaseModel):
    message: str


class RoomLatestMessage(BaseModel):
    room_id: str
    room_name: str
    latest_message: str | None = None
    latest_message_role: str | None = None
    latest_message_at: str | None = None
    activity_at: str | None = None
    last_opened_at: str | None = None
    created_at: str | None = None
    has_messages: bool = False


def get_chat_service() -> ChatService:
    return ChatService()


redis_client = RedisClient()


def normalize_sources(raw_sources: list[Any]) -> list[Source]:
    normalized_sources: list[Source] = []
    for item in raw_sources:
        if isinstance(item, dict):
            normalized_sources.append(
                Source(
                    source=str(item.get("source", "")),
                    page=item.get("page"),
                )
            )
        else:
            normalized_sources.append(Source(source=str(item)))
    return normalized_sources


def normalize_history_message(message: dict[str, Any]) -> ChatHistoryMessage:
    return ChatHistoryMessage(
        role=str(message.get("role", "")),
        content=str(message.get("content", "")),
        timestamp=normalize_timestamp(
            message.get("timestamp") or message.get("created_at")
        ),
    )


def build_message_preview(content: str | None, max_length: int = 160) -> str | None:
    if not content:
        return None

    normalized = " ".join(content.split()).strip()
    if not normalized:
        return None

    if len(normalized) <= max_length:
        return normalized

    return normalized[: max_length - 3].rstrip() + "..."


def latest_activity_sort_key(room_summary: RoomLatestMessage) -> str:
    return (
        room_summary.activity_at
        or room_summary.latest_message_at
        or room_summary.last_opened_at
        or room_summary.created_at
        or ""
    )


@router.get("/rooms/latest", response_model=list[RoomLatestMessage])
async def get_rooms_with_latest_messages(
    limit: int = Query(default=50, ge=1, le=200),
    current_user: str = Depends(get_current_user),
):
    """
    Return rooms in an inbox-like format with the latest message preview first.
    This allows the client to show WhatsApp-style room previews and resume from
    the most recent activity.
    """
    try:
        db = get_database()
        user_object_id = parse_object_id(current_user, "user_id")

        rooms = await db.rooms.find({"user_id": user_object_id}).to_list(length=1000)
        if not rooms:
            return []

        room_ids = [room["_id"] for room in rooms]
        latest_messages_cursor = db.messages.aggregate(
            [
                {"$match": {"room_id": {"$in": room_ids}}},
                {"$sort": {"room_id": 1, "created_at": -1}},
                {
                    "$group": {
                        "_id": "$room_id",
                        "content": {"$first": "$content"},
                        "role": {"$first": "$role"},
                        "created_at": {"$first": "$created_at"},
                    }
                },
            ]
        )
        latest_messages = await latest_messages_cursor.to_list(length=len(room_ids))
        latest_message_map = {item["_id"]: item for item in latest_messages}

        summaries: list[RoomLatestMessage] = []
        for room in rooms:
            latest_message = latest_message_map.get(room["_id"])
            latest_message_at = normalize_timestamp(
                latest_message.get("created_at") if latest_message else None
            )
            last_opened_at = normalize_timestamp(room.get("last_opened_at"))
            created_at = normalize_timestamp(room.get("created_at"))
            activity_at = (
                latest_message_at
                or last_opened_at
                or normalize_timestamp(room.get("updated_at"))
                or created_at
            )

            summaries.append(
                RoomLatestMessage(
                    room_id=str(room["_id"]),
                    room_name=room.get("name", "New Chat"),
                    latest_message=build_message_preview(
                        latest_message.get("content") if latest_message else None
                    ),
                    latest_message_role=(
                        str(latest_message.get("role")) if latest_message else None
                    ),
                    latest_message_at=latest_message_at,
                    activity_at=activity_at,
                    last_opened_at=last_opened_at,
                    created_at=created_at,
                    has_messages=latest_message is not None,
                )
            )

        summaries.sort(key=latest_activity_sort_key, reverse=True)
        return summaries[:limit]
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Failed to fetch room latest messages for user_id=%s",
            current_user,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch latest room messages",
        ) from exc


@router.post("/", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def chat(
    request: ChatRequest,
    user_id: str = Depends(get_current_user),
    chat_service: ChatService = Depends(get_chat_service),
):
    """
    Ask a question to the RAG system (room-based, JWT-protected)
    """
    try:
        db = get_database()
        await get_owned_room_or_404(db, request.room_id, user_id)

        result = await chat_service.chat(
            room_id=request.room_id,
            user_id=user_id,
            user_query=request.message,
        )
        logger.info(
            "Chat response generated for room_id=%s answer_len=%s",
            request.room_id,
            len(result.get("answer") or ""),
        )

        return ChatResponse(
            room_id=request.room_id,
            answer=result["answer"],
            sources=normalize_sources(result.get("sources", [])),
            timestamp=result["timestamp"],
            used_web_search=result.get("used_web_search", False),
            ingested_to_qdrant=result.get("ingested_to_qdrant", False),
            quality_score=result.get("quality_score", 0.0),
            total_docs=result.get("total_docs", 0),
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Chat failed for room_id=%s", request.room_id, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process chat request",
        ) from exc


@router.get("/history/{room_id}", response_model=list[ChatHistoryMessage])
async def get_chat_history(
    room_id: str,
    response: Response,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    limit: int | None = Query(default=None, ge=1, le=100),
    current_user: str = Depends(get_current_user),
):
    """
    Get chat history for a room.
    Page 1 returns the newest messages.
    Page 2 returns the previous batch, and so on.
    Messages inside each page are returned oldest -> newest so the UI can append
    them naturally when the user scrolls upward.
    """
    try:
        db = get_database()
        room_object_id, _, _ = await get_owned_room_or_404(db, room_id, current_user)
        effective_page_size = limit or page_size
        skip = (page - 1) * effective_page_size

        if page == 1:
            history = redis_client.get_raw_chat_history(room_id, limit=effective_page_size)
        else:
            history = []

        logger.info(
            "History request room=%s page=%s page_size=%s redis_messages=%s",
            room_id,
            page,
            effective_page_size,
            len(history),
        )
        if history and len(history) >= effective_page_size:
            response.headers["X-Page"] = str(page)
            response.headers["X-Page-Size"] = str(effective_page_size)
            response.headers["X-Has-More"] = "true" if len(history) == effective_page_size else "false"
            response.headers["X-Next-Page"] = str(page + 1) if len(history) == effective_page_size else ""
            return [normalize_history_message(message) for message in history]

        messages = await (
            db.messages.find({"room_id": room_object_id})
            .sort([("created_at", -1)])
            .skip(skip)
            .limit(effective_page_size)
            .to_list(length=effective_page_size)
        )
        messages.reverse()

        logger.info(
            "History from Mongo: %s messages for room %s page=%s",
            len(messages),
            room_id,
            page,
        )
        if not messages:
            response.headers["X-Page"] = str(page)
            response.headers["X-Page-Size"] = str(effective_page_size)
            response.headers["X-Has-More"] = "false"
            response.headers["X-Next-Page"] = ""
            return []

        if page == 1:
            cache_messages = await (
                db.messages.find({"room_id": room_object_id})
                .sort([("created_at", 1)])
                .to_list(length=100)
            )
            redis_client.clear_history(room_id)
            for message in cache_messages[-100:]:
                redis_client.append_message(
                    session_id=room_id,
                    role=message.get("role", ""),
                    content=message.get("content", ""),
                )

        response.headers["X-Page"] = str(page)
        response.headers["X-Page-Size"] = str(effective_page_size)
        response.headers["X-Has-More"] = "true" if len(messages) == effective_page_size else "false"
        response.headers["X-Next-Page"] = str(page + 1) if len(messages) == effective_page_size else ""

        return [normalize_history_message(message) for message in messages]
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to fetch chat history for room_id=%s", room_id, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch chat history",
        ) from exc


@router.delete(
    "/history/{room_id}",
    response_model=ClearHistoryResponse,
    status_code=status.HTTP_200_OK,
)
async def clear_chat_history(
    room_id: str,
    current_user: str = Depends(get_current_user),
):
    """
    Clear Redis chat history for a room.
    """
    try:
        db = get_database()
        await get_owned_room_or_404(db, room_id, current_user)
        redis_client.clear_history(room_id)
        return {"message": f"Chat history cleared for room {room_id}"}
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to clear chat history for room_id=%s", room_id, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete chat history",
        ) from exc
