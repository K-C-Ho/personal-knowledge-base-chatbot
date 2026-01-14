"""
Unit tests for retrieval module.
"""
import os
import tempfile
import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document
from langchain_core.runnables.history import RunnableWithMessageHistory

from src.retrieval import (
    load_llm,
    build_cot_chain_with_history,
    build_bm25_retriever,
    rrf_merge,
)
from src.session import (
    get_session_history,
    clear_session_history,
    clear_all_session_histories,
    list_sessions,
    _session_store,
)


# ============== Fixtures ==============

@pytest.fixture
def temp_documents_dir():
    """Create a temporary directory with mock document files."""
    temp_dir = tempfile.mkdtemp()
    
    # Create mock document files
    files = ["doc1.txt", "doc2.md", "doc3.pdf"]
    for filename in files:
        filepath = os.path.join(temp_dir, filename)
        with open(filepath, 'w') as f:
            f.write(f"Content of {filename}")
    
    yield temp_dir
    
    # Cleanup
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def empty_documents_dir():
    """Create an empty temporary directory."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    
    # Cleanup
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_vector_store():
    """Create a mock FAISS vector store."""
    mock_vs = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="Retrieved document 1"),
        Document(page_content="Retrieved document 2"),
    ]
    mock_vs.as_retriever.return_value = mock_retriever
    return mock_vs


@pytest.fixture
def mock_llm():
    """Create a mock LLM."""
    mock = MagicMock()
    mock.invoke.return_value = "This is a mock response."
    return mock


@pytest.fixture(autouse=True)
def clear_sessions_before_test():
    """Clear all session histories before each test."""
    _session_store.clear()
    yield
    _session_store.clear()


# ============== Tests for rrf_merge ==============

def test_rrf_merge_returns_list():
    """Test that rrf_merge returns a list."""
    inputs = {
        "retriever1": [Document(page_content="Doc 1")],
        "retriever2": [Document(page_content="Doc 2")],
    }
    
    result = rrf_merge(inputs)
    
    assert isinstance(result, list)


def test_rrf_merge_returns_documents():
    """Test that rrf_merge returns Document objects."""
    inputs = {
        "retriever1": [Document(page_content="Doc 1")],
    }
    
    result = rrf_merge(inputs)
    
    assert all(isinstance(doc, Document) for doc in result)


def test_rrf_merge_merges_multiple_retrievers():
    """Test that rrf_merge merges results from multiple retrievers."""
    inputs = {
        "faiss": [Document(page_content="FAISS doc")],
        "bm25": [Document(page_content="BM25 doc")],
    }
    
    result = rrf_merge(inputs)
    
    contents = [doc.page_content for doc in result]
    assert "FAISS doc" in contents
    assert "BM25 doc" in contents


def test_rrf_merge_with_empty_inputs():
    """Test rrf_merge with empty inputs."""
    result = rrf_merge({})
    
    assert result == []


def test_rrf_merge_with_overlapping_documents():
    """Test rrf_merge with documents appearing in multiple retrievers."""
    inputs = {
        "retriever1": [Document(page_content="Common doc"), Document(page_content="Doc A")],
        "retriever2": [Document(page_content="Common doc"), Document(page_content="Doc B")],
    }
    
    result = rrf_merge(inputs)
    
    # Common doc should appear only once in result
    contents = [doc.page_content for doc in result]
    assert contents.count("Common doc") == 1


def test_rrf_merge_respects_k_parameter():
    """Test rrf_merge respects k parameter."""
    inputs = {
        "retriever1": [Document(page_content=f"Doc {i}") for i in range(10)],
    }
    
    result = rrf_merge(inputs, k=3)
    
    assert len(result) <= 3


def test_rrf_merge_uses_env_k():
    """Test rrf_merge uses RETRIEVAL_K from environment."""
    inputs = {
        "retriever1": [Document(page_content=f"Doc {i}") for i in range(10)],
    }
    
    with patch.dict(os.environ, {"RETRIEVAL_K": "2"}):
        result = rrf_merge(inputs)
    
    assert len(result) <= 2


# ============== Tests for build_bm25_retriever ==============

def test_build_bm25_retriever_returns_retriever():
    """Test that build_bm25_retriever returns a retriever."""
    chunks = [Document(page_content="Test chunk")]
    
    result = build_bm25_retriever(chunks, k=5)
    
    assert result is not None


def test_build_bm25_retriever_with_multiple_chunks():
    """Test build_bm25_retriever with multiple chunks."""
    chunks = [
        Document(page_content="Chunk 1"),
        Document(page_content="Chunk 2"),
        Document(page_content="Chunk 3"),
    ]
    
    result = build_bm25_retriever(chunks, k=5)
    
    assert result is not None


def test_build_bm25_retriever_returns_none_when_no_chunks():
    """Test build_bm25_retriever returns None when no chunks provided."""
    result = build_bm25_retriever([], k=5)
    
    assert result is None


def test_build_bm25_retriever_returns_none_when_none_chunks():
    """Test build_bm25_retriever returns None when None chunks provided."""
    result = build_bm25_retriever(None, k=5)
    
    assert result is None


def test_build_bm25_retriever_returns_none_when_no_k():
    """Test build_bm25_retriever returns None when k is not provided."""
    chunks = [Document(page_content="Test chunk")]
    
    result = build_bm25_retriever(chunks, k=None)
    
    assert result is None


def test_build_bm25_retriever_with_custom_k():
    """Test build_bm25_retriever with custom k parameter."""
    chunks = [Document(page_content="Test chunk")]
    
    retriever = build_bm25_retriever(chunks, k=10)
    
    assert retriever is not None
    assert retriever.k == 10


def test_build_bm25_retriever_has_invoke_method():
    """Test that the returned retriever has invoke method."""
    chunks = [Document(page_content="Test chunk about Python programming")]
    
    retriever = build_bm25_retriever(chunks, k=5)
    
    assert retriever is not None
    assert hasattr(retriever, 'invoke')


# ============== Tests for load_llm ==============

@patch('src.retrieval.OllamaLLM')
def test_load_llm_returns_llm(mock_ollama):
    """Test that load_llm returns an LLM instance."""
    mock_instance = MagicMock()
    mock_ollama.return_value = mock_instance
    
    result = load_llm()
    
    assert result is not None
    mock_ollama.assert_called_once()


@patch('src.retrieval.OllamaLLM')
def test_load_llm_uses_default_model(mock_ollama):
    """Test that load_llm uses default model when env not set."""
    mock_instance = MagicMock()
    mock_ollama.return_value = mock_instance
    
    with patch.dict(os.environ, {}, clear=True):
        # Remove OLLAMA_MODEL if it exists
        os.environ.pop("OLLAMA_MODEL", None)
        load_llm()
    
    mock_ollama.assert_called()


@patch('src.retrieval.OllamaLLM')
@patch.dict(os.environ, {"OLLAMA_MODEL": "mistral:7b"})
def test_load_llm_uses_env_model(mock_ollama):
    """Test that load_llm uses model from environment variable."""
    mock_instance = MagicMock()
    mock_ollama.return_value = mock_instance
    
    load_llm()
    
    mock_ollama.assert_called_once_with(model="mistral:7b")


@patch('src.retrieval.OllamaLLM')
@patch.dict(os.environ, {"OLLAMA_MODEL": "llama3.1:8b"})
def test_load_llm_with_llama_model(mock_ollama):
    """Test load_llm with llama model."""
    mock_instance = MagicMock()
    mock_ollama.return_value = mock_instance
    
    load_llm()
    
    mock_ollama.assert_called_once_with(model="llama3.1:8b")


@patch('src.retrieval.OllamaLLM')
@patch.dict(os.environ, {"OLLAMA_MODEL": "codellama:13b"})
def test_load_llm_with_codellama_model(mock_ollama):
    """Test load_llm with codellama model."""
    mock_instance = MagicMock()
    mock_ollama.return_value = mock_instance
    
    load_llm()
    
    mock_ollama.assert_called_once_with(model="codellama:13b")


@patch('src.retrieval.OllamaLLM')
def test_load_llm_idempotent(mock_ollama):
    """Test that multiple calls to load_llm work correctly."""
    mock_instance = MagicMock()
    mock_ollama.return_value = mock_instance
    
    result1 = load_llm()
    result2 = load_llm()
    
    assert result1 is not None
    assert result2 is not None


# ============== Tests for Session History Management ==============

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


def test_get_session_history_default_max_messages():
    """Test get_session_history uses default max messages."""
    session_id = "test-session-3"
    
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MAX_HISTORY_LENGTH", None)
        history = get_session_history(session_id)
    
    assert history is not None


def test_get_session_history_with_env_max_messages():
    """Test get_session_history uses MAX_HISTORY_LENGTH from env."""
    session_id = "test-session-4"
    
    with patch.dict(os.environ, {"MAX_HISTORY_LENGTH": "10"}):
        history = get_session_history(session_id)
    
    assert history is not None


def test_get_session_history_trims_when_exceeds_max():
    """Test that get_session_history trims history when it exceeds max."""
    session_id = "test-session-5"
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
    session_id = "test-session-6"
    
    history = get_session_history(session_id, max_messages=5)
    
    assert history is not None


def test_clear_session_history_returns_true_when_exists():
    """Test that clear_session_history returns True when session exists."""
    session_id = "test-session-7"
    get_session_history(session_id)
    
    result = clear_session_history(session_id)
    
    assert result is True
    assert session_id not in _session_store


def test_clear_session_history_returns_false_when_not_exists():
    """Test that clear_session_history returns False when session doesn't exist."""
    result = clear_session_history("nonexistent-session")
    
    assert result is False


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


# ============== Tests for build_cot_chain_with_history ==============

@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_returns_tuple(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test that build_cot_chain_with_history returns a tuple."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    result = build_cot_chain_with_history(document_files=["test.txt"])
    
    assert isinstance(result, tuple)
    assert len(result) == 2


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_returns_chain_and_session_id(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test that build_cot_chain_with_history returns chain and session_id."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    chain, session_id = build_cot_chain_with_history(document_files=["test.txt"])
    
    assert chain is not None
    assert session_id is not None
    assert isinstance(session_id, str)


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_auto_generates_session_id(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test that session_id is auto-generated when not provided."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    _, session_id1 = build_cot_chain_with_history(document_files=["test.txt"])
    
    mock_ingest.reset_mock()
    mock_build_vs.reset_mock()
    mock_bm25.reset_mock()
    
    _, session_id2 = build_cot_chain_with_history(document_files=["test.txt"])
    
    assert session_id1 != session_id2  # Should be unique UUIDs


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_uses_provided_session_id(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test that provided session_id is used."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    _, session_id = build_cot_chain_with_history(
        document_files=["test.txt"],
        session_id="my-custom-session"
    )
    
    assert session_id == "my-custom-session"


@patch('src.retrieval.ingest_documents')
def test_build_cot_chain_with_history_returns_none_when_ingest_fails(mock_ingest):
    """Test build_cot_chain_with_history returns (None, None) when ingestion fails."""
    mock_ingest.return_value = None
    
    chain, session_id = build_cot_chain_with_history(document_files=["test.txt"])
    
    assert chain is None
    assert session_id is None


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_with_custom_k(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test build_cot_chain_with_history with custom k parameter."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    chain, _ = build_cot_chain_with_history(document_files=["test.txt"], k=10)
    
    assert chain is not None
    mock_vs.as_retriever.assert_called_once_with(search_kwargs={"k": 30})  # k * 3 for FAISS


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_with_custom_llm(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test build_cot_chain_with_history with custom LLM."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    custom_llm = MagicMock()
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    chain, _ = build_cot_chain_with_history(document_files=["test.txt"], llm=custom_llm)
    
    assert chain is not None
    mock_load_llm.assert_not_called()


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_calls_load_llm_when_none(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test build_cot_chain_with_history calls load_llm when no LLM provided."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    build_cot_chain_with_history(document_files=["test.txt"], llm=None)
    
    mock_load_llm.assert_called_once()


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.list_document_files')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_uses_list_document_files(mock_load_llm, mock_list_files, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test build_cot_chain_with_history calls list_document_files when no files provided."""
    mock_list_files.return_value = ["auto_detected.txt"]
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    build_cot_chain_with_history(document_files=None)
    
    mock_list_files.assert_called_once()
    mock_ingest.assert_called_once_with(["auto_detected.txt"])


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_default_max_history(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test build_cot_chain_with_history uses default max_history_length."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MAX_HISTORY_LENGTH", None)
        chain, _ = build_cot_chain_with_history(document_files=["test.txt"])
    
    assert chain is not None


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_with_env_max_history(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test build_cot_chain_with_history uses MAX_HISTORY_LENGTH from env."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    with patch.dict(os.environ, {"MAX_HISTORY_LENGTH": "10"}):
        chain, _ = build_cot_chain_with_history(document_files=["test.txt"])
    
    assert chain is not None


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_with_custom_max_history(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test build_cot_chain_with_history with custom max_history_length."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    chain, _ = build_cot_chain_with_history(
        document_files=["test.txt"],
        max_history_length=30
    )
    
    assert chain is not None


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_creates_retriever(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test that build_cot_chain_with_history creates a retriever."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    build_cot_chain_with_history(document_files=["test.txt"])
    
    mock_vs.as_retriever.assert_called_once()
    mock_bm25.assert_called_once()


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_has_invoke_method(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test that the returned chain has invoke method."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    chain, _ = build_cot_chain_with_history(document_files=["test.txt"])
    
    assert chain is not None
    assert hasattr(chain, 'invoke')


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_is_runnable_with_message_history(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test that the returned chain is RunnableWithMessageHistory."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    chain, _ = build_cot_chain_with_history(document_files=["test.txt"])
    
    assert chain is not None
    # RunnableWithMessageHistory should have get_session_history capability
    assert isinstance(chain, RunnableWithMessageHistory)


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_with_env_retrieval_k(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test build_cot_chain_with_history uses RETRIEVAL_K from environment."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    with patch.dict(os.environ, {"RETRIEVAL_K": "7"}):
        build_cot_chain_with_history(document_files=["test.txt"])
    
    mock_vs.as_retriever.assert_called_once_with(search_kwargs={"k": 21})  # 7 * 3


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.build_bm25_retriever')
@patch('src.retrieval.ingest_documents')
@patch('src.retrieval.load_llm')
def test_build_cot_chain_with_history_with_empty_file_list(mock_load_llm, mock_ingest, mock_bm25, mock_build_vs, mock_llm):
    """Test build_cot_chain_with_history with empty document file list."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_load_llm.return_value = mock_llm
    mock_bm25_retriever = MagicMock()
    mock_bm25.return_value = mock_bm25_retriever
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value = MagicMock()
    mock_build_vs.return_value = mock_vs
    
    chain, _ = build_cot_chain_with_history(document_files=[])
    
    mock_ingest.assert_called_once_with([])


@patch('src.retrieval.build_vector_store')
@patch('src.retrieval.ingest_documents')
def test_build_cot_chain_with_history_returns_none_when_vector_store_fails(mock_ingest, mock_build_vs):
    """Test build_cot_chain_with_history returns (None, None) when vector store fails."""
    mock_ingest.return_value = [Document(page_content="Test chunk")]
    mock_build_vs.return_value = None
    
    chain, session_id = build_cot_chain_with_history(document_files=["test.txt"])
    
    assert chain is None
    assert session_id is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])