from datetime import datetime, timezone
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.api._utils import get_owned_room_or_404
from app.db.mongodb import get_database
from app.dependencies.auth import get_current_user

logger = logging.getLogger(__name__)

router = APIRouter(tags=["users"])


class LastRoomResponse(BaseModel):
    status: str
    last_room_id: str


@router.patch("/me/last_room/{room_id}", response_model=LastRoomResponse)
async def set_last_room(room_id: str, user_id: str = Depends(get_current_user)):
    db = get_database()
    try:
        room_object_id, user_object_id, _ = await get_owned_room_or_404(
            db, room_id, user_id
        )

        await db.users.update_one(
            {"_id": user_object_id},
            {
                "$set": {
                    "last_room_id": room_object_id,
                    "updated_at": datetime.now(timezone.utc),
                }
            },
        )
        await db.rooms.update_one(
            {"_id": room_object_id},
            {"$set": {"last_opened_at": datetime.now(timezone.utc)}},
        )
        return {"status": "ok", "last_room_id": room_id}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to update last room for user_id=%s", user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update last room",
        ) from exc
