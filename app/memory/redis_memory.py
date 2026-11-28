# app/memory/redis_memory.py
import redis
from typing import List, Dict
from app.core.config import settings
import logging
import time
import json

logger = logging.getLogger(__name__)

class RedisClient:
    _instance = None

    def __new__(cls):
        """Singleton pattern - create only one real connection"""
        if cls._instance is None:
            cls._instance = super(RedisClient, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance
    logger.warning(f"[Redis DEBUG] settings.REDIS_URL is: {settings.REDIS_URL!r}")

    def _ensure_connection(self) -> bool:
        """Ensure we have a live Redis connection (lazy reconnect)."""
        if self.client:
            try:
                self.client.ping()
                return True
            except Exception as e:
                logger.warning(f"[Redis PING FAIL] {type(e).__name__}: {e}")
                self.client = None
        # Reconnect if missing or unhealthy
        try:
            self.client = redis.Redis.from_url(
                settings.REDIS_URL,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=10,
                socket_keepalive=True,
                retry_on_timeout=True,
            )
            self.client.ping()
            logger.info("Redis connection (re)established successfully")
            return True
        except Exception as e:
            logger.warning(f"[Redis RECONNECT FAIL] {type(e).__name__}: {e}")
            self.client = None
            return False

    def get_client(self):
        """Return a live Redis client or None if unavailable."""
        if self._ensure_connection():
            return self.client
        return None

    def _initialize(self):
        """Initialize Redis connection once"""
        try:
            self.client = redis.Redis.from_url(
                settings.REDIS_URL,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=10,
                socket_keepalive = True,
                retry_on_timeout = True, 
            )
            # Test connection
            self.client.ping()
            logger.info("Redis connection established successfully")
        except Exception as e:
            # logger.error(f"Failed to connect to Redis: {e}")
            logger.warning(f"[Redis CONNECT FAIl] {type(e).__name__}: {e}")
            self.client = None  # will be handled gracefully

        self.ttl = settings.REDIS_TTL or 604800  # 7 days default

    def get_chat_history(self, session_id: str) -> str:
        """Get formatted chat history for prompt"""
        if not self._ensure_connection():
            return "No history available (Redis not connected)"

        try:
            # We'll store messages as list under key like: chat:session:abc123
            key = f"chat:session:{session_id}"
            messages = self.client.lrange(key, -10, -1)  # get all items

            if not messages:
                return "No previous conversation."

            history_str = ""
            # Limit to last 10 messages to keep context reasonable
            for msg_json in messages[-10:]:
                try:
                    import json
                    msg = json.loads(msg_json)
                    role = "User" if msg.get("role") == "user" else "Assistant"
                    history_str += f"{role}: {msg['content']}\n"
                except:
                    continue

            return history_str.strip() or "No previous conversation."

        except Exception as e:
            logger.error(f"Error reading chat history: {e}")
            return "History unavailable due to error"

    def append_message(self, session_id: str, role: str, content: str):
        """Append new message to history"""
        if not self._ensure_connection():
            logger.warning("Redis not connected - message not saved")
            return

        try:
            key = f"chat:session:{session_id}"
            message = {
                "role": role,
                "content": content,
                "timestamp": str(int(time.time()))
            }
            pipe = self.client.pipeline(transaction=True)
            pipe.rpush(key, json.dumps(message))
            pipe.ltrim(key, -50,-1) #keep last 50 messages
            pipe.expire(key, self.ttl)
            pipe.execute()
            # self.client.rpush(key, json.dumps(message))
            # self.client.expire(key, self.ttl)  # set TTL
            print("Message saved successfully!")

        except Exception as e:
            logger.error(f"Failed to save message to Redis: {e}",exc_info=True)
    
    def get_raw_chat_history(self, session_id: str, limit: int = 50) -> List[Dict]:
            
            """Returns the raw chat history as a list of message dictionaries.
        Useful for API responses / frontend display.
        
        Returns: list of dicts like [{"role": "user", "content": "...", "timestamp": "..."}, ...]
                 sorted oldest → newest
                 Returns empty list if no history or error"""
            if not self._ensure_connection():
                logger.warning("Redis not connected - returning empty history")
                return []

            try:
                key = f"chat:session:{session_id}"
                # Get all messages (or last N if you want to limit memory)
                # messages_json = self.client.lrange(key, 0, limit - 1)
                messages_json = self.client.lrange(key, -limit, - 1)

                if not messages_json:
                    return []

                history = []
                for msg_json in messages_json:
                    try:
                        msg = json.loads(msg_json)
                        # Ensure minimal required fields
                        if "role" in msg and "content" in msg:
                            history.append({
                                "role": msg["role"],
                                "content": msg["content"],
                                "timestamp": msg.get("timestamp", None)
                            })
                    except json.JSONDecodeError:
                        logger.warning(f"Invalid JSON in history for {session_id}")
                        continue
                    except Exception as e:
                        logger.error(f"Error parsing message: {e}")
                        continue

                # Already oldest → newest because LRANGE 0,-1 + RPUSH
                return history

            except Exception as e:
                logger.error(f"Error fetching raw chat history: {e}", exc_info=True)
                return []

    # Optional: clear history
    def clear_history(self, session_id: str):
        if self._ensure_connection():
            key = f"chat:session:{session_id}"  
            self.client.delete(key)
