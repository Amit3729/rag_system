from datetime import datetime, timezone
from app.models.base import MongBaseModel

class UserModel(MongBaseModel):
    email: str
    password_hash: str
    is_active: bool
    created_at: datetime = datetime.now(timezone.utc)

