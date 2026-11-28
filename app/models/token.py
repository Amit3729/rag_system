from datetime import datetime, timezone
from bson import ObjectId
from app.models.base import MongBaseModel, PyObjectId


class RefreshTokenModel(MongBaseModel):
    user_id: PyObjectId
    token: str 
    expires_at: datetime
    created_at: datetime = datetime.now(timezone.utc)
    revoked: bool = False