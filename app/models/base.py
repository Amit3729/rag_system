from bson import ObjectId
from pydantic import BaseModel, Field


class PyObjectId(ObjectId):
    @classmethod
    def __get_validators__(cls):
        # Pydantic v1 & v2 compatible custom type validator
        yield cls.validate
    
    @classmethod
    def validate(cls, v, info=None):  # info is for Pydantic v2 compatibility
        # Accept already-constructed ObjectId
        if isinstance(v, ObjectId):
            return v
        if not ObjectId.is_valid(v):
            raise ValueError("Invalid ObjectId")
        return ObjectId(v)
    
class MongBaseModel(BaseModel):
    id: PyObjectId = Field(default_factory= PyObjectId, alias="id")

    class Config:
        arbitrary_types_allowed = True
        json_encoders = {ObjectId : str}
        allow_population_by_field_name = True 
    
