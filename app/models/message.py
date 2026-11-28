from datetime import datetime, timezone
from typing import Literal
from app.models.base import MongBaseModel, PyObjectId
from pydantic import Field

class MessageModel(MongBaseModel):
    room_id: PyObjectId
    user_id: PyObjectId
    role: Literal["user", "assistant", "system"]
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
