from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging
from contextlib import asynccontextmanager

from app.api.health import router as heath_router
from app.api.ingest import router as ingest_router
from app.api.chat import router as chat_router
from app.db.mongodb import connect_to_mongo, close_mongo_connection
from app.api.auth import router as auth_router
from app.api.rooms import router as room_router
from app.api.users import router as user_router
from app.api.voice import router as voice_router


logging.basicConfig(
    level = logging.INFO,
    format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s" 
)


logger = logging.getLogger(__name__)

# Lifespan handler 
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Starting application...")
    await connect_to_mongo()
    yield
    logger.info("🛑 Shutting down application...")
    close_mongo_connection()


# FastApi App

app = FastAPI(
    title = "Krishi Sahayogi API",
    description = "AI farming assistant for Nepali farmers",
    version= "1.0.0",
    lifespan= lifespan
)

# CORS (adjust origins for production)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers 
app.include_router(heath_router)

app.include_router(chat_router, prefix="/chat")
app.include_router(ingest_router, prefix="/ingest")
app.include_router(room_router, prefix="/rooms")

app.include_router(auth_router, prefix="/auth")
app.include_router(user_router, prefix="/user")
app.include_router(voice_router, prefix="/voice")

@app.get("/test-rooms")
async def test_rooms():
    return {"message": "Rooms router is included"}


@app.get("/")
async def root():
    return {
        "service": "krishi-sahayogi-api",
        "status": "running",
        "docs": "/docs",
        "health": "/health"
    }