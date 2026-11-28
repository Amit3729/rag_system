from fastapi import APIRouter, Depends
from app.memory.redis_memory import RedisClient
from app.vectorstores.qdrant_store import get_qdrant_client
import time
from typing import Dict
from app.db.mongodb import get_database
from app.core.config import settings

router = APIRouter(prefix="/health" , tags=["health"])

@router.get("/", response_model=Dict)
async def health_check():
    return {
        "status": "healthy",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "service": "krishi-sahayogi-api"
    }



@router.get("/detailed")
async def detailed_health_check():
    status = {
        "status": "healthy",
        "components": {}
    }

    # Redis health check
    try:
        redis_client = RedisClient().client

        if redis_client:
            redis_client.ping()
            status["components"]["redis"] = {"status" : "up"}
        else:
            raise RuntimeError("Redis client not initialized")
    except Exception as e:
        status["components"]["redis"] = {
            "status": "down",
            "error": str(e)
        }
        status["status"] = "degraded"
    
    # Qdrant health
    try:
        qdrant_client = get_qdrant_client()
        qdrant_client.get_collection(settings.QDRANT_COLLECTION)
        status["components"]["qdrant"] = {"status" : "up"}
    except Exception as e:
        status["components"]["qdrant"] = {
            "status":"down",
            "error": str(e)
        }
        status["status"] = "degraded"

     # 🔥 MongoDB (THIS MUST EXIST)
    try:
        db = get_database()
        await db.command("ping")
        status["components"]["mongo"] = {"status": "up"}
    except Exception as e:
        status["components"]["mongo"] = {
            "status": "down",
            "error": str(e)
        }
        status["status"] = "degraded"


    return status