"""Session memory package."""
from src.session.memory import SessionStore
from src.config import get_settings

settings = get_settings()

if settings.database_url:
    from src.session.db_memory import DBSessionStore
    # Use DB store if configured
    store_instance = DBSessionStore(db_url=settings.database_url)
else:
    store_instance = SessionStore()

def get_session_store():
    return store_instance

__all__ = ["get_session_store"]
