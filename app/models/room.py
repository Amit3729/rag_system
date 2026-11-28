from datetime import datetime, timezone
from app.models.base import MongBaseModel, PyObjectId

class RoomModel(MongBaseModel):
    user_id: PyObjectId
    name: str 
    description: str | None = None
    created_at : datetime = datetime.now(timezone.utc)
    