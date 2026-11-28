from pydantic import BaseModel

class CreateRoomRequest(BaseModel):
    name: str
    description: str | None = None 

class RoomResponse(BaseModel):
    id: str
    name: str
    description: str | None