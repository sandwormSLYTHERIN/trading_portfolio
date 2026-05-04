"""
Application configuration — loads from .env, exposes a singleton Settings object.

Uses Google Gemini instead of OpenAI. The Gemini client is lazily initialized
to avoid import-time API calls (important for testing without a key).
"""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load .env from project root
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_env_path)


class Settings(BaseModel):
    """Immutable application settings derived from environment variables."""

    # --- LLM (required for production, mocked in tests) ---
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = Field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))

    # --- Application ---
    app_env: str = Field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    
    # --- Optional Connections ---
    database_url: str = Field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    pgvector_database_url: str = Field(default_factory=lambda: os.getenv("PGVECTOR_DATABASE_URL", ""))
    redis_url: str = Field(default_factory=lambda: os.getenv("REDIS_URL", ""))

    # --- Pipeline ---
    pipeline_timeout_seconds: int = Field(
        default=30,
        description="Total timeout for the full pipeline (safety → classify → agent → stream).",
    )
    safety_guard_max_ms: float = Field(
        default=10.0,
        description="Safety guard must complete within this many milliseconds.",
    )

    # --- Session ---
    max_session_turns: int = Field(
        default=50,
        description="Maximum conversation turns kept in session memory.",
    )
    session_ttl_minutes: int = Field(
        default=60,
        description="Sessions expire after this many minutes of inactivity.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton accessor for application settings."""
    return Settings()


def get_gemini_model():
    """
    Lazily create and return a Gemini GenerativeModel.

    Separated from Settings so tests can mock this without needing a real API key.
    """
    import google.generativeai as genai

    settings = get_settings()
    genai.configure(api_key=settings.gemini_api_key)
    return genai.GenerativeModel(settings.gemini_model)
