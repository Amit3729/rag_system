from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Groq
    GROQ_API_KEY: str
    GROQ_FAST_MODEL: str
    GROQ_REASONING_MODEL: str

    # Embeddings
    EMBEDDING_MODEL: str

    # Qdrant
    QDRANT_URL: str
    QDRANT_API_KEY: str
    QDRANT_COLLECTION: str

    # Redis
    REDIS_URL: str
    REDIS_PASSWORD: str | None = None
    REDIS_TTL: int

    # RAG
    CHUNK_SIZE: int
    CHUNK_OVERLAP: int
    SIMILARITY_TOP_K: int
    MAX_CONTEXT_TOKENS: int

    # Cache
    CACHE_ENABLED: bool
    CACHE_PREFIX: str

    # MongoDB
    MONGO_URI: str
    MONGO_DB: str

    # Auth: set a long random value in .env for anything beyond local dev
    JWT_SECRET_KEY: str = "dev-only-change-me"

    # KYC: defaults point at the fake demo bank (uvicorn app.kyc.demo_bank:app --port 8001)
    KYC_API_BASE: str = "http://localhost:8001"
    KYC_API_TOKEN: str = "demo-token"
    KYC_ADDRESS_DATA_PATH: str = "address_data.json"
    USE_MCP: bool = False

    class Config:
        env_file = ".env"
        extra = "ignore"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
