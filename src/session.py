"""
Session management module for RAG.
"""

import os
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory

# In-memory session storage for chat history
_session_store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(
    session_id: str,
    max_messages: int = None
) -> BaseChatMessageHistory:
    """
    Get or create chat history for a session.
    
    Args:
        session_id: Unique identifier for the conversation session.
        max_messages: Maximum number of messages to keep. Defaults to
                     MAX_HISTORY_LENGTH env var or 20 (10 pairs).
    
    Returns:
        Chat message history instance for the session.
    """
    if max_messages is None:
        max_messages = int(os.getenv("MAX_HISTORY_LENGTH", "20"))

    if session_id not in _session_store:
        _session_store[session_id] = InMemoryChatMessageHistory()

    history = _session_store[session_id]

    # Trim history if it exceeds max_messages
    if len(history.messages) > max_messages:
        # Keep only the most recent messages
        history.messages = history.messages[-max_messages:]

    return history


def clear_session_history(session_id: str) -> bool:
    """
    Clear chat history for a specific session.
    
    Args:
        session_id: Unique identifier for the conversation session.
    
    Returns:
        True if session was found and cleared, False otherwise.
    """
    if session_id in _session_store:
        del _session_store[session_id]
        return True
    return False


def clear_all_session_histories() -> int:
    """
    Clear all chat histories from memory.
    
    Returns:
        Number of sessions cleared.
    """
    count = len(_session_store)
    _session_store.clear()
    return count


def list_sessions() -> list[str]:
    """
    List all active session IDs.
    
    Returns:
        List of session IDs with stored chat history.
    """
    return list(_session_store.keys())