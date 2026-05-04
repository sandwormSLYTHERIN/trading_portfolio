"""
Valura AI — FastAPI application.

Exposes a single POST /query endpoint that runs the full pipeline
(safety → classify → route → agent) and streams the response via SSE.

No JSON fallback — SSE is the only response mode (per assignment spec).
"""
import json
import logging
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from src.models import QueryRequest, UserProfile
from src.pipeline import run_pipeline

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# User fixture loader
# ---------------------------------------------------------------------------
FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "users"

_user_cache: dict[str, UserProfile] = {}


def _load_user(user_id: str) -> UserProfile:
    """Load a user profile from fixtures. Cached after first load."""
    if user_id in _user_cache:
        return _user_cache[user_id]

    for path in FIXTURES_DIR.glob("*.json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("user_id") == user_id:
            user = UserProfile(**data)
            _user_cache[user_id] = user
            return user

    raise FileNotFoundError(f"No fixture for user {user_id}")


# ---------------------------------------------------------------------------
# Rate Limiter
# ---------------------------------------------------------------------------
_rate_limits: dict[str, list[float]] = {}
MAX_REQUESTS_PER_MINUTE = 20

def _check_rate_limit(user_id: str) -> bool:
    """Simple sliding window rate limiter: max 20 requests per minute per user."""
    now = time.time()
    if user_id not in _rate_limits:
        _rate_limits[user_id] = []
        
    # Remove timestamps older than 60 seconds
    _rate_limits[user_id] = [t for t in _rate_limits[user_id] if now - t < 60]
    
    if len(_rate_limits[user_id]) >= MAX_REQUESTS_PER_MINUTE:
        return False
        
    _rate_limits[user_id].append(now)
    return True


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Valura AI — Investment Co-Investor",
    description=(
        "AI agent ecosystem that helps novice investors build, monitor, "
        "grow, and protect their portfolio."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "valura-ai"}


@app.post("/query")
async def query_endpoint(request: QueryRequest):
    """
    Main query endpoint — runs the full pipeline and streams via SSE.

    Accepts a user query and runs: safety guard → classifier → agent → stream.
    All responses are Server-Sent Events (SSE). No JSON fallback.

    Event types:
      - safety_block: query was blocked by safety guard
      - classification: classifier result (agent, intent, entities)
      - agent_start: agent is about to run
      - agent_result: structured agent response
      - error: pipeline error (timeout, internal error)
      - done: stream complete, includes timing info
    """
    # Load user profile
    try:
        user = _load_user(request.user_id)
    except FileNotFoundError:
        async def error_stream():
            yield {
                "event": "error",
                "data": json.dumps({
                    "type": "user_not_found",
                    "message": f"User {request.user_id} not found.",
                }),
            }
            yield {"event": "done", "data": json.dumps({})}
        return EventSourceResponse(error_stream())

    # Rate limiting
    if not _check_rate_limit(request.user_id):
        async def rate_limit_stream():
            yield {
                "event": "error",
                "data": json.dumps({
                    "type": "rate_limit_exceeded",
                    "message": "Too many requests. Please try again later.",
                }),
            }
            yield {"event": "done", "data": json.dumps({})}
        return EventSourceResponse(rate_limit_stream())

    # Run the pipeline and stream events
    async def event_stream():
        async for event in run_pipeline(request, user):
            yield {
                "event": event["event"],
                "data": json.dumps(event["data"]),
            }

    return EventSourceResponse(event_stream())


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)
