"""
Test session memory for conversation follow-up resolution.

Tests the session store directly and validates that conversation
history is correctly maintained and retrieved.
"""
import pytest

from src.session.memory import SessionStore


def test_session_create_and_retrieve():
    """Session should be created and history should be retrievable."""
    store = SessionStore()
    sid = store.create_session()
    assert sid.startswith("sess_")

    store.add_turn(sid, "user", "hello")
    store.add_turn(sid, "assistant", "Hi! How can I help?")

    history = store.get_history(sid)
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "hello"


def test_session_user_turns_only():
    """get_user_turns should return only user messages."""
    store = SessionStore()
    sid = store.create_session()

    store.add_turn(sid, "user", "What's happening with Nvidia?")
    store.add_turn(sid, "assistant", "NVDA is up 2%...")
    store.add_turn(sid, "user", "How much do I own?")

    user_turns = store.get_user_turns(sid)
    assert len(user_turns) == 2
    assert user_turns[0] == "What's happening with Nvidia?"
    assert user_turns[1] == "How much do I own?"


def test_session_max_turns():
    """Session should cap at max_turns."""
    store = SessionStore(max_turns=5)
    sid = store.create_session()

    for i in range(10):
        store.add_turn(sid, "user", f"turn {i}")

    history = store.get_history(sid)
    assert len(history) == 5
    # Should keep the most recent turns
    assert history[0]["content"] == "turn 5"


def test_session_get_or_create():
    """get_or_create should return existing session or create new."""
    store = SessionStore()

    # New session
    sid1 = store.get_or_create(None)
    assert sid1.startswith("sess_")

    # Existing session
    sid2 = store.get_or_create(sid1)
    assert sid2 == sid1

    # Invalid session → creates new
    sid3 = store.get_or_create("nonexistent_session")
    assert sid3 != sid1


def test_session_metadata():
    """Turns should support metadata."""
    store = SessionStore()
    sid = store.create_session()

    store.add_turn(sid, "user", "hello", {"classifier": {"agent": "general_query"}})
    history = store.get_history(sid)
    assert len(history) == 1


def test_session_empty_history():
    """New session should have empty history."""
    store = SessionStore()
    sid = store.create_session()
    history = store.get_history(sid)
    assert history == []
