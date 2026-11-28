from app.db.mongodb import get_database
from app.models.message import MessageModel

class MessageRepository:
    def __init__(self):
        self.db = get_database()
        self.collection = self.db.messages

    async def create(self, message: MessageModel):
        await self.collection.insert_one(
            message.model_dump(by_alias=True)
        )

    async def get_by_room(self, room_id, limit: int = 100):
        cursor = (
            self.collection
            .find({"room_id": room_id})
            .sort("created_at", 1)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)