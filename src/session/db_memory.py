"""
Database-backed session store for conversation history.
Uses SQLAlchemy to persist sessions to SQLite, Postgres, etc.
"""
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import Column, DateTime, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import get_settings
from src.models import ConversationTurn

logger = logging.getLogger(__name__)

Base = declarative_base()


class SessionModel(Base):
    __tablename__ = "sessions"
    id = Column(String, primary_key=True)
    last_access = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class TurnModel(Base):
    __tablename__ = "turns"
    id = Column(String, primary_key=True)
    session_id = Column(String, index=True)
    role = Column(String)
    content = Column(String)
    timestamp = Column(DateTime)
    metadata_json = Column(String)


class DBSessionStore:
    """SQLAlchemy-backed conversation session store."""

    def __init__(self, db_url: str, max_turns: int = 50, ttl_minutes: int = 60):
        self._engine = create_engine(db_url, connect_args={"check_same_thread": False} if "sqlite" in db_url else {})
        Base.metadata.create_all(self._engine)
        self._SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self._engine)
        self._max_turns = max_turns
        self._ttl = timedelta(minutes=ttl_minutes)

    def create_session(self) -> str:
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        with self._SessionLocal() as db:
            db_session = SessionModel(id=session_id)
            db.add(db_session)
            db.commit()
        return session_id

    def get_or_create(self, session_id: Optional[str] = None) -> str:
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
        with self._SessionLocal() as db:
            # Ensure session exists
            if not db.query(SessionModel).filter(SessionModel.id == session_id).first():
                db.add(SessionModel(id=session_id))
            
            turn = TurnModel(
                id=uuid.uuid4().hex,
                session_id=session_id,
                role=role,
                content=content,
                timestamp=datetime.now(timezone.utc),
                metadata_json=json.dumps(metadata or {}),
            )
            db.add(turn)
            
            # Update last access
            db.query(SessionModel).filter(SessionModel.id == session_id).update(
                {"last_access": datetime.now(timezone.utc)}
            )
            
            # Cap turns
            turns = db.query(TurnModel).filter(TurnModel.session_id == session_id).order_by(TurnModel.timestamp.desc()).all()
            if len(turns) > self._max_turns:
                for t in turns[self._max_turns:]:
                    db.delete(t)
            
            db.commit()

    def get_history(self, session_id: str) -> list[dict]:
        with self._SessionLocal() as db:
            db.query(SessionModel).filter(SessionModel.id == session_id).update(
                {"last_access": datetime.now(timezone.utc)}
            )
            db.commit()
            
            turns = db.query(TurnModel).filter(TurnModel.session_id == session_id).order_by(TurnModel.timestamp.asc()).all()
            return [{"role": t.role, "content": t.content} for t in turns]

    def get_user_turns(self, session_id: str) -> list[str]:
        with self._SessionLocal() as db:
            turns = db.query(TurnModel).filter(
                TurnModel.session_id == session_id,
                TurnModel.role == "user"
            ).order_by(TurnModel.timestamp.asc()).all()
            return [t.content for t in turns]

    def _is_valid(self, session_id: str) -> bool:
        with self._SessionLocal() as db:
            session = db.query(SessionModel).filter(SessionModel.id == session_id).first()
            if not session:
                return False
                
            # SQLite stores dates slightly differently, ensure tzinfo
            last_access = session.last_access
            if last_access.tzinfo is None:
                last_access = last_access.replace(tzinfo=timezone.utc)
                
            if (datetime.now(timezone.utc) - last_access) > self._ttl:
                # Cleanup expired inline
                db.delete(session)
                db.query(TurnModel).filter(TurnModel.session_id == session_id).delete()
                db.commit()
                return False
            return True

    def cleanup_expired(self) -> int:
        now = datetime.now(timezone.utc)
        cutoff = now - self._ttl
        removed = 0
        with self._SessionLocal() as db:
            expired = db.query(SessionModel).filter(SessionModel.last_access < cutoff).all()
            for session in expired:
                db.delete(session)
                db.query(TurnModel).filter(TurnModel.session_id == session.id).delete()
                removed += 1
            db.commit()
        return removed
