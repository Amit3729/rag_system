# from motor.motor_asyncio import AsyncIOMotorClient
# from app.core.config import settings

# client: AsyncIOMotorClient = None

# async def connect_to_mongo():
#     global client
#     print("🔥 connect_to_mongo CALLED")
#     client = AsyncIOMotorClient(settings.MONGO_URI)
#     await client.admin.command("ping")
#     print("✅ MongoDB connected")


# def close_mongo_connection():
#     global client
#     if client:
#         client.close()


# def get_database():
#     if client is None:
#         raise RuntimeError("MongoDB client is not initialized")
#     return client[settings.MONGO_DB]

from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings
import certifi

client: AsyncIOMotorClient = None

def _tls_options(uri: str) -> dict:
    """TLS for MongoDB Atlas (mongodb+srv:// or ?tls=true), none for a local/Docker mongo."""
    lowered = uri.lower()
    if lowered.startswith("mongodb+srv://") or "tls=true" in lowered or "ssl=true" in lowered:
        return {"tls": True, "tlsCAFile": certifi.where()}
    return {}


async def connect_to_mongo():
    global client
    print("🔥 connect_to_mongo CALLED")
    client = AsyncIOMotorClient(settings.MONGO_URI, **_tls_options(settings.MONGO_URI))
    await client.admin.command("ping")
    print("✅ MongoDB connected")


def close_mongo_connection():
    global client
    if client:
        client.close()


def get_database():
    if client is None:
        raise RuntimeError("MongoDB client is not initialized")
    return client[settings.MONGO_DB]