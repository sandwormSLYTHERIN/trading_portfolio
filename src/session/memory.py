"""
In-memory session store for conversation history.

Design decision: in-memory dict-based store.
Justification:
  - Assignment is a demo — persistence across restarts is not required
  - No external dependency (no DB setup needed)
  - Trades durability for simplicity in a time-boxed exercise
  - Production would use Redis (for TTL + cross-process sharing) or Postgres

Sessions auto-expire after `session_ttl_minutes` of inactivity and are capped
at `max_session_turns` to prevent unbounded memory growth.
"""
import uuid
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Optional

from src.models import ConversationTurn


class SessionStore:
    """Thread-safe in-memory conversation session store."""

    def __init__(self, max_turns: int = 50, ttl_minutes: int = 60):
        self._sessions: dict[str, list[ConversationTurn]] = {}
        self._last_access: dict[str, datetime] = {}
        self._lock = Lock()
        self._max_turns = max_turns
        self._ttl = timedelta(minutes=ttl_minutes)

    def create_session(self) -> str:
        """Create a new session and return its ID."""
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._sessions[session_id] = []
            self._last_access[session_id] = datetime.now(timezone.utc)
        return session_id

    def get_or_create(self, session_id: Optional[str] = None) -> str:
        """Return the given session_id if valid, or create a new one."""
        if session_id and self._is_valid(session_id):
            return session_id
        return self.create_session()

    def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[dict] = None,
    ) -> None:
        """Add a conversation turn to a session."""
        turn = ConversationTurn(
            role=role,
            content=content,
            timestamp=datetime.now(timezone.utc),
            metadata=metadata or {},
        )
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = []
            self._sessions[session_id].append(turn)
            # Cap turns to prevent unbounded growth
            if len(self._sessions[session_id]) > self._max_turns:
                self._sessions[session_id] = self._sessions[session_id][-self._max_turns:]
            self._last_access[session_id] = datetime.now(timezone.utc)

    def get_history(self, session_id: str) -> list[dict]:
        """
        Get conversation history as a list of {role, content} dicts.
        Returns only user turns for the classifier (it only needs user context).
        """
        with self._lock:
            self._last_access[session_id] = datetime.now(timezone.utc)
            turns = self._sessions.get(session_id, [])
            return [
                {"role": t.role, "content": t.content}
                for t in turns
            ]

    def get_user_turns(self, session_id: str) -> list[str]:
        """Get only user turn contents — used for classifier context."""
        with self._lock:
            turns = self._sessions.get(session_id, [])
            return [t.content for t in turns if t.role == "user"]

    def _is_valid(self, session_id: str) -> bool:
        """Check if a session exists and hasn't expired."""
        with self._lock:
            if session_id not in self._sessions:
                return False
            last = self._last_access.get(session_id)
            if last and (datetime.now(timezone.utc) - last) > self._ttl:
                # Expired — clean up
                del self._sessions[session_id]
                del self._last_access[session_id]
                return False
            return True

    def cleanup_expired(self) -> int:
        """Remove expired sessions. Returns number of sessions removed."""
        now = datetime.now(timezone.utc)
        removed = 0
        with self._lock:
            expired = [
                sid for sid, last in self._last_access.items()
                if (now - last) > self._ttl
            ]
            for sid in expired:
                del self._sessions[sid]
                del self._last_access[sid]
                removed += 1
        return removed
