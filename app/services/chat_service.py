from datetime import datetime, timezone
from typing import Dict, Any
from bson import ObjectId

from app.chains.rag_chain import RAGChain
from app.memory.redis_memory import RedisClient
from app.repositories.message_repository import MessageRepository
from app.models.message import MessageModel
from app.memory.topic_memory import TopicMemory

# ── KYC imports ────────────────────────────────────────────────────────
from app.services.kyc_service import (
    start_kyc,
    process_kyc_message,
    is_kyc_active,
    view_kyc,
)
from app.chains.kyc_router import detect_kyc_intent


class ChatService:
    """Handles chat flow:
       - KYC session routing (per room_id)
       - stores conversation in Redis
       - stores messages in MongoDB
       - calls RAGChain with web search fallback
    """

    def __init__(self):
        self.rag_chain = RAGChain(
            min_docs_threshold=2,
            enable_web_fallback=True,
            auto_ingest=True
        )
        self.redis = RedisClient()
        self.messages = MessageRepository()
        self.topic_memory = None

    async def _save_messages(
        self,
        room_oid: ObjectId,
        user_oid: ObjectId,
        room_id: str,
        user_query: str,
        answer: str,
    ):
        """Helper: persist one user+assistant exchange to MongoDB and Redis."""
        await self.messages.create(MessageModel(
            room_id=room_oid,
            user_id=user_oid,
            role="user",
            content=user_query,
        ))
        await self.messages.create(MessageModel(
            room_id=room_oid,
            user_id=user_oid,
            role="assistant",
            content=answer,
        ))
        self.redis.append_message(session_id=room_id, role="user",      content=user_query)
        self.redis.append_message(session_id=room_id, role="assistant", content=answer)

    def _make_response(
        self,
        room_id: str,
        answer: str,
        sources: list | None = None,
        **extra,
    ) -> Dict[str, Any]:
        return {
            "session_id":        room_id,
            "answer":            answer,
            "sources":           sources or [],
            "timestamp":         datetime.now(timezone.utc).isoformat(),
            "used_web_search":   extra.get("used_web_search",   False),
            "ingested_to_qdrant":extra.get("ingested_to_qdrant",False),
            "quality_score":     extra.get("quality_score",     0.0),
            "total_docs":        extra.get("total_docs",        0),
        }

    async def chat(
        self,
        room_id: str,
        user_id: str,
        user_query: str,
    ) -> Dict[str, Any]:

        room_oid = ObjectId(room_id)
        user_oid = ObjectId(user_id)

        # ── 1. KYC intent detection — before active-session routing ────
        #    This lets the user type "kyc" again to reopen the bank menu
        #    instead of treating that message as form-field input.
        kyc = detect_kyc_intent(user_query)

        if kyc["intent"] == "view":
            answer = view_kyc()
            await self._save_messages(room_oid, user_oid, room_id, user_query, answer)
            return self._make_response(room_id, answer)

        if kyc["intent"] == "start":
            answer = start_kyc(room_id, bank_choice=user_query)
            await self._save_messages(room_oid, user_oid, room_id, user_query, answer)
            return self._make_response(room_id, answer)

        # ── 2. Active KYC session — feed message directly to agent ─────
        #    Each room_id has its own independent KYC session in memory,
        #    so multiple users in different rooms work simultaneously.
        if is_kyc_active(room_id):
            response, is_done = process_kyc_message(room_id, user_query)
            await self._save_messages(room_oid, user_oid, room_id, user_query, response)
            return self._make_response(room_id, response)

        # ── 3. Duplicate-reply fast path (your existing logic) ─────────
        recent = self.redis.get_raw_chat_history(room_id, limit=10)
        if len(recent) >= 2:
            for i in range(len(recent) - 2, -1, -1):
                cur = recent[i]
                nxt = recent[i + 1] if i + 1 < len(recent) else None
                if (
                    cur.get("role") == "user"
                    and (cur.get("content") or "") == user_query
                    and nxt
                    and nxt.get("role") == "assistant"
                ):
                    return self._make_response(room_id, nxt.get("content") or "")

        # ── 4. Normal RAG flow (your existing logic, unchanged) ─────────
        await self.messages.create(MessageModel(
            room_id=room_oid,
            user_id=user_oid,
            role="user",
            content=user_query,
        ))

        topic_memory = TopicMemory(self.redis.get_client())
        topic_state  = topic_memory.update_from_user_text(room_id, user_query)

        history_text = self.redis.get_chat_history(session_id=room_id)
        if history_text.startswith("No history") or history_text.startswith("No previous"):
            history_text = ""

        rag_result = await self.rag_chain.run(
            query=user_query,
            history=history_text,
            topic_state=topic_state,
        )

        answer  = rag_result["answer"]
        sources = rag_result.get("sources", [])

        await self.messages.create(MessageModel(
            room_id=room_oid,
            user_id=user_oid,
            role="assistant",
            content=answer,
        ))
        self.redis.append_message(session_id=room_id, role="user",      content=user_query)
        self.redis.append_message(session_id=room_id, role="assistant", content=answer)

        return self._make_response(
            room_id,
            answer,
            sources=[{"source": src, "page": None} for src in sources],
            used_web_search=    rag_result.get("used_web_search",    False),
            ingested_to_qdrant= rag_result.get("ingested_to_qdrant", False),
            quality_score=      rag_result.get("quality_score",      0.0),
            total_docs=         rag_result.get("total_docs",         0),
        )
