"""
Unit tests for session management module.
"""
import os
import pytest
from unittest.mock import patch
from langchain_core.chat_history import BaseChatMessageHistory

from src.session import (
    get_session_history,
    clear_session_history,
    clear_all_session_histories,
    list_sessions,
    _session_store,
)


# ============== Fixtures ==============

@pytest.fixture(autouse=True)
def clear_sessions_before_test():
    """Clear all session histories before and after each test."""
    _session_store.clear()
    yield
    _session_store.clear()


# ============== Tests for get_session_history ==============

def test_get_session_history_creates_new_session():
    """Test that get_session_history creates a new session."""
    session_id = "test-session-1"
    
    history = get_session_history(session_id)
    
    assert history is not None
    assert session_id in _session_store


def test_get_session_history_returns_existing_session():
    """Test that get_session_history returns existing session."""
    session_id = "test-session-2"
    
    history1 = get_session_history(session_id)
    history1.add_user_message("Hello")
    
    history2 = get_session_history(session_id)
    
    assert history1 is history2
    assert len(history2.messages) == 1


def test_get_session_history_returns_base_chat_message_history():
    """Test that get_session_history returns BaseChatMessageHistory instance."""
    session_id = "test-session-3"
    
    history = get_session_history(session_id)
    
    assert isinstance(history, BaseChatMessageHistory)


def test_get_session_history_default_max_messages():
    """Test get_session_history uses default max messages."""
    session_id = "test-session-4"
    
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MAX_HISTORY_LENGTH", None)
        history = get_session_history(session_id)
    
    assert history is not None


def test_get_session_history_with_env_max_messages():
    """Test get_session_history uses MAX_HISTORY_LENGTH from env."""
    session_id = "test-session-5"
    
    with patch.dict(os.environ, {"MAX_HISTORY_LENGTH": "10"}):
        history = get_session_history(session_id)
    
    assert history is not None


def test_get_session_history_trims_when_exceeds_max():
    """Test that get_session_history trims history when it exceeds max."""
    session_id = "test-session-6"
    max_messages = 4
    
    # Create history and add more messages than max
    history = get_session_history(session_id, max_messages=max_messages)
    for i in range(10):
        history.add_user_message(f"User message {i}")
        history.add_ai_message(f"AI message {i}")
    
    # Call again to trigger trimming
    history = get_session_history(session_id, max_messages=max_messages)
    
    assert len(history.messages) <= max_messages


def test_get_session_history_with_custom_max_messages():
    """Test get_session_history with custom max_messages parameter."""
    session_id = "test-session-7"
    
    history = get_session_history(session_id, max_messages=5)
    
    assert history is not None


def test_get_session_history_preserves_message_order():
    """Test that messages are preserved in order after trimming."""
    session_id = "test-session-8"
    max_messages = 4
    
    history = get_session_history(session_id, max_messages=100)
    history.add_user_message("First message")
    history.add_ai_message("First response")
    history.add_user_message("Second message")
    history.add_ai_message("Second response")
    history.add_user_message("Third message")
    history.add_ai_message("Third response")
    
    # Trigger trimming
    history = get_session_history(session_id, max_messages=max_messages)
    
    # Should keep the most recent messages
    assert len(history.messages) == max_messages
    # The last message should be "Third response"
    assert "Third" in history.messages[-1].content


def test_get_session_history_multiple_sessions_independent():
    """Test that multiple sessions are independent."""
    session_id_1 = "test-session-9a"
    session_id_2 = "test-session-9b"
    
    history1 = get_session_history(session_id_1)
    history1.add_user_message("Message for session 1")
    
    history2 = get_session_history(session_id_2)
    history2.add_user_message("Message for session 2")
    
    assert len(history1.messages) == 1
    assert len(history2.messages) == 1
    assert history1.messages[0].content != history2.messages[0].content


def test_get_session_history_with_empty_session_id():
    """Test get_session_history with empty string session ID."""
    session_id = ""
    
    history = get_session_history(session_id)
    
    assert history is not None
    assert "" in _session_store


def test_get_session_history_with_special_characters_in_session_id():
    """Test get_session_history with special characters in session ID."""
    session_id = "test-session_!@#$%^&*()"
    
    history = get_session_history(session_id)
    
    assert history is not None
    assert session_id in _session_store


# ============== Tests for clear_session_history ==============

def test_clear_session_history_returns_true_when_exists():
    """Test that clear_session_history returns True when session exists."""
    session_id = "test-session-10"
    get_session_history(session_id)
    
    result = clear_session_history(session_id)
    
    assert result is True
    assert session_id not in _session_store


def test_clear_session_history_returns_false_when_not_exists():
    """Test that clear_session_history returns False when session doesn't exist."""
    result = clear_session_history("nonexistent-session")
    
    assert result is False


def test_clear_session_history_removes_messages():
    """Test that clearing session history removes all messages."""
    session_id = "test-session-11"
    history = get_session_history(session_id)
    history.add_user_message("Test message")
    
    clear_session_history(session_id)
    
    # Creating a new session should have no messages
    new_history = get_session_history(session_id)
    assert len(new_history.messages) == 0


def test_clear_session_history_does_not_affect_other_sessions():
    """Test that clearing one session doesn't affect others."""
    session_id_1 = "test-session-12a"
    session_id_2 = "test-session-12b"
    
    history1 = get_session_history(session_id_1)
    history1.add_user_message("Message 1")
    
    history2 = get_session_history(session_id_2)
    history2.add_user_message("Message 2")
    
    clear_session_history(session_id_1)
    
    assert session_id_1 not in _session_store
    assert session_id_2 in _session_store
    assert len(history2.messages) == 1


# ============== Tests for clear_all_session_histories ==============

def test_clear_all_session_histories_clears_all():
    """Test that clear_all_session_histories clears all sessions."""
    # Create multiple sessions
    get_session_history("session-a")
    get_session_history("session-b")
    get_session_history("session-c")
    
    count = clear_all_session_histories()
    
    assert count == 3
    assert len(_session_store) == 0


def test_clear_all_session_histories_returns_zero_when_empty():
    """Test clear_all_session_histories returns 0 when no sessions."""
    count = clear_all_session_histories()
    
    assert count == 0


def test_clear_all_session_histories_returns_correct_count():
    """Test clear_all_session_histories returns correct count."""
    # Create sessions
    for i in range(5):
        get_session_history(f"session-{i}")
    
    count = clear_all_session_histories()
    
    assert count == 5


def test_clear_all_session_histories_removes_all_messages():
    """Test that clearing all histories removes all messages."""
    session_ids = ["session-x", "session-y", "session-z"]
    for session_id in session_ids:
        history = get_session_history(session_id)
        history.add_user_message(f"Message for {session_id}")
    
    clear_all_session_histories()
    
    # All sessions should be gone
    for session_id in session_ids:
        assert session_id not in _session_store


# ============== Tests for list_sessions ==============

def test_list_sessions_returns_all_session_ids():
    """Test that list_sessions returns all session IDs."""
    get_session_history("session-x")
    get_session_history("session-y")
    get_session_history("session-z")
    
    sessions = list_sessions()
    
    assert len(sessions) == 3
    assert "session-x" in sessions
    assert "session-y" in sessions
    assert "session-z" in sessions


def test_list_sessions_returns_empty_when_no_sessions():
    """Test that list_sessions returns empty list when no sessions."""
    sessions = list_sessions()
    
    assert sessions == []


def test_list_sessions_returns_list():
    """Test that list_sessions returns a list type."""
    sessions = list_sessions()
    
    assert isinstance(sessions, list)


def test_list_sessions_after_clearing_one():
    """Test list_sessions after clearing one session."""
    get_session_history("session-1")
    get_session_history("session-2")
    get_session_history("session-3")
    
    clear_session_history("session-2")
    
    sessions = list_sessions()
    
    assert len(sessions) == 2
    assert "session-1" in sessions
    assert "session-2" not in sessions
    assert "session-3" in sessions


def test_list_sessions_after_clearing_all():
    """Test list_sessions after clearing all sessions."""
    get_session_history("session-a")
    get_session_history("session-b")
    
    clear_all_session_histories()
    
    sessions = list_sessions()
    
    assert sessions == []


# ============== Integration Tests ==============

def test_session_workflow():
    """Test a complete session workflow."""
    session_id = "workflow-test"
    
    # Create session and add messages
    history = get_session_history(session_id)
    assert len(history.messages) == 0
    
    history.add_user_message("Hello")
    history.add_ai_message("Hi there!")
    assert len(history.messages) == 2
    
    # Retrieve same session
    same_history = get_session_history(session_id)
    assert len(same_history.messages) == 2
    
    # Verify session is listed
    sessions = list_sessions()
    assert session_id in sessions
    
    # Clear session
    result = clear_session_history(session_id)
    assert result is True
    
    # Session should be gone
    sessions = list_sessions()
    assert session_id not in sessions


def test_multiple_sessions_workflow():
    """Test workflow with multiple sessions."""
    session_ids = ["user-1", "user-2", "user-3"]
    
    # Create sessions with messages
    for session_id in session_ids:
        history = get_session_history(session_id)
        history.add_user_message(f"Hello from {session_id}")
    
    # Verify all sessions exist
    sessions = list_sessions()
    assert len(sessions) == 3
    
    # Clear all
    count = clear_all_session_histories()
    assert count == 3
    
    # Verify all cleared
    sessions = list_sessions()
    assert len(sessions) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
