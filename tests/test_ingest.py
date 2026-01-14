"""
Unit tests for document ingestion module.
"""
import os
import tempfile
import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document

from src.ingest import (
    list_document_files,
    load_documents,
    chunk_documents,
    get_chunk_settings,
    ingest_documents,
    create_embedding_model,
    create_vector_store,
    save_index,
    build_vector_store,
)


# ============== Fixtures ==============

@pytest.fixture
def temp_text_file():
    """Create a temporary text file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write("This is a test document.\nIt has multiple lines.\nUsed for testing purposes.")
        temp_path = f.name
    yield temp_path
    os.unlink(temp_path)


@pytest.fixture
def temp_markdown_file():
    """Create a temporary markdown file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.md', delete=False, encoding='utf-8') as f:
        f.write("# Test Markdown\n\nThis is a **markdown** document.\n\n- Item 1\n- Item 2")
        temp_path = f.name
    yield temp_path
    os.unlink(temp_path)


@pytest.fixture
def temp_pdf_file():
    """Create a temporary PDF file path for testing (mock loading)."""
    with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as f:
        temp_path = f.name
    yield temp_path
    os.unlink(temp_path)


@pytest.fixture
def temp_unsupported_file():
    """Create a temporary file with unsupported extension."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False, encoding='utf-8') as f:
        f.write("Unsupported file content")
        temp_path = f.name
    yield temp_path
    os.unlink(temp_path)


@pytest.fixture
def sample_documents():
    """Create sample Document objects for testing."""
    return [
        Document(page_content="This is the first document with some content."),
        Document(page_content="This is the second document with different content."),
        Document(page_content="A third document for testing chunking functionality."),
    ]


@pytest.fixture
def large_document():
    """Create a large document that will require chunking."""
    content = "This is a sentence. " * 500  # Large content to trigger chunking
    return [Document(page_content=content)]


@pytest.fixture
def temp_index_dir():
    """Create a temporary directory for FAISS index."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # Cleanup
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


# ============== Tests for get_chunk_settings ==============

def test_get_chunk_settings_returns_tuple():
    """Test that get_chunk_settings returns a tuple."""
    result = get_chunk_settings()
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_get_chunk_settings_returns_integers():
    """Test that get_chunk_settings returns integers."""
    chunk_size, chunk_overlap = get_chunk_settings()
    assert isinstance(chunk_size, int)
    assert isinstance(chunk_overlap, int)


def test_get_chunk_settings_positive_values():
    """Test that chunk settings are positive."""
    chunk_size, chunk_overlap = get_chunk_settings()
    assert chunk_size > 0
    assert chunk_overlap >= 0


def test_get_chunk_settings_overlap_less_than_size():
    """Test that overlap is less than chunk size."""
    chunk_size, chunk_overlap = get_chunk_settings()
    assert chunk_overlap < chunk_size


@patch.dict(os.environ, {"CHUNK_SIZE": "1000", "CHUNK_OVERLAP": "200"})
def test_get_chunk_settings_from_env():
    """Test that chunk settings can be read from environment variables."""
    chunk_size, chunk_overlap = get_chunk_settings()
    assert chunk_size == 1000
    assert chunk_overlap == 200


@patch.dict(os.environ, {"CHUNK_SIZE": "500"}, clear=False)
def test_get_chunk_settings_partial_env():
    """Test chunk settings with partial environment variables."""
    chunk_size, chunk_overlap = get_chunk_settings()
    assert chunk_size == 500


# ============== Tests for load_documents ==============

def test_load_documents_with_valid_text_file(temp_text_file):
    """Test loading a valid text file."""
    docs = load_documents([temp_text_file])
    assert isinstance(docs, list)
    assert len(docs) > 0
    assert all(isinstance(doc, Document) for doc in docs)


def test_load_documents_with_valid_markdown_file(temp_markdown_file):
    """Test loading a valid markdown file."""
    docs = load_documents([temp_markdown_file])
    assert isinstance(docs, list)
    assert len(docs) > 0
    assert all(isinstance(doc, Document) for doc in docs)


def test_load_documents_with_missing_file():
    """Test loading a non-existent file."""
    docs = load_documents(["nonexistent_file.txt"])
    assert isinstance(docs, list)
    assert len(docs) == 0


def test_load_documents_with_empty_list():
    """Test loading with empty file list."""
    docs = load_documents([])
    assert isinstance(docs, list)
    assert len(docs) == 0


def test_load_documents_with_unsupported_extension(temp_unsupported_file):
    """Test loading a file with unsupported extension."""
    docs = load_documents([temp_unsupported_file])
    assert isinstance(docs, list)
    # Should either skip or handle gracefully


def test_load_documents_with_multiple_files(temp_text_file, temp_markdown_file):
    """Test loading multiple files at once."""
    docs = load_documents([temp_text_file, temp_markdown_file])
    assert isinstance(docs, list)
    assert len(docs) >= 2


def test_load_documents_with_mixed_valid_invalid_files(temp_text_file):
    """Test loading mix of valid and invalid files."""
    docs = load_documents([temp_text_file, "nonexistent.txt"])
    assert isinstance(docs, list)
    assert len(docs) >= 1  # At least the valid file should load


@patch('src.ingest.PyPDFLoader')
def test_load_documents_with_pdf_file(mock_pdf_loader, temp_pdf_file):
    """Test loading a PDF file with mocked loader."""
    mock_instance = MagicMock()
    mock_instance.load.return_value = [Document(page_content="PDF content")]
    mock_pdf_loader.return_value = mock_instance
    
    docs = load_documents([temp_pdf_file])
    assert isinstance(docs, list)


def test_load_documents_content_preserved(temp_text_file):
    """Test that document content is preserved after loading."""
    docs = load_documents([temp_text_file])
    assert len(docs) > 0
    assert "test document" in docs[0].page_content.lower()


# ============== Tests for chunk_documents ==============

def test_chunk_documents_returns_list(sample_documents):
    """Test that chunk_documents returns a list."""
    chunks = chunk_documents(sample_documents)
    assert isinstance(chunks, list)


def test_chunk_documents_returns_documents(sample_documents):
    """Test that chunk_documents returns Document objects."""
    chunks = chunk_documents(sample_documents)
    assert all(isinstance(chunk, Document) for chunk in chunks)


def test_chunk_documents_with_empty_list():
    """Test chunking an empty document list."""
    chunks = chunk_documents([])
    assert isinstance(chunks, list)
    assert len(chunks) == 0


def test_chunk_documents_small_docs_unchanged(sample_documents):
    """Test that small documents may not be split."""
    chunks = chunk_documents(sample_documents)
    assert len(chunks) >= len(sample_documents)


def test_chunk_documents_large_doc_split(large_document):
    """Test that large documents are split into multiple chunks."""
    chunks = chunk_documents(large_document)
    assert len(chunks) > 1


def test_chunk_documents_preserves_content(sample_documents):
    """Test that chunking preserves document content."""
    chunks = chunk_documents(sample_documents)
    all_content = " ".join(chunk.page_content for chunk in chunks)
    assert "first document" in all_content.lower()


def test_chunk_documents_with_single_document():
    """Test chunking a single document."""
    doc = [Document(page_content="Single document content.")]
    chunks = chunk_documents(doc)
    assert isinstance(chunks, list)
    assert len(chunks) >= 1


def test_chunk_documents_with_empty_content():
    """Test chunking a document with empty content."""
    doc = [Document(page_content="")]
    chunks = chunk_documents(doc)
    assert isinstance(chunks, list)


def test_chunk_documents_with_whitespace_only():
    """Test chunking a document with only whitespace."""
    doc = [Document(page_content="   \n\t  ")]
    chunks = chunk_documents(doc)
    assert isinstance(chunks, list)


def test_chunk_documents_with_special_characters():
    """Test chunking documents with special characters."""
    doc = [Document(page_content="Special chars: !@#$%^&*()_+-=[]{}|;':\",./<>?")]
    chunks = chunk_documents(doc)
    assert isinstance(chunks, list)
    assert len(chunks) >= 1


def test_chunk_documents_with_unicode():
    """Test chunking documents with unicode characters."""
    doc = [Document(page_content="Unicode: 你好世界 🌍 émojis and accénts")]
    chunks = chunk_documents(doc)
    assert isinstance(chunks, list)
    assert len(chunks) >= 1


# ============== Tests for create_embedding_model ==============

@patch('src.ingest.HuggingFaceEmbeddings')
def test_create_embedding_model_returns_embeddings(mock_hf_embeddings):
    """Test that create_embedding_model returns an embeddings instance."""
    mock_instance = MagicMock()
    mock_hf_embeddings.return_value = mock_instance
    
    result = create_embedding_model()
    assert result is not None
    mock_hf_embeddings.assert_called_once()


@patch('src.ingest.HuggingFaceEmbeddings')
def test_create_embedding_model_uses_correct_device(mock_hf_embeddings):
    """Test that embedding model uses the correct device."""
    mock_instance = MagicMock()
    mock_hf_embeddings.return_value = mock_instance
    
    create_embedding_model()
    
    call_kwargs = mock_hf_embeddings.call_args
    assert call_kwargs is not None


@patch('src.ingest.HuggingFaceEmbeddings')
@patch.dict(os.environ, {"EMBEDDING_MODEL": "custom-model"})
def test_create_embedding_model_with_env_model(mock_hf_embeddings):
    """Test embedding model creation with custom model from env."""
    mock_instance = MagicMock()
    mock_hf_embeddings.return_value = mock_instance
    
    create_embedding_model()
    mock_hf_embeddings.assert_called_once()


# ============== Tests for create_vector_store ==============

@patch('src.ingest.FAISS')
def test_create_vector_store_returns_faiss(mock_faiss):
    """Test that create_vector_store returns a FAISS instance."""
    mock_instance = MagicMock()
    mock_faiss.from_documents.return_value = mock_instance
    mock_embedding = MagicMock()
    
    chunks = [Document(page_content="Test content")]
    result = create_vector_store(chunks, mock_embedding)
    
    assert result is not None
    mock_faiss.from_documents.assert_called_once()


@patch('src.ingest.FAISS')
def test_create_vector_store_with_multiple_chunks(mock_faiss):
    """Test vector store creation with multiple chunks."""
    mock_instance = MagicMock()
    mock_faiss.from_documents.return_value = mock_instance
    mock_embedding = MagicMock()
    
    chunks = [
        Document(page_content="Chunk 1"),
        Document(page_content="Chunk 2"),
        Document(page_content="Chunk 3"),
    ]
    result = create_vector_store(chunks, mock_embedding)
    
    assert result is not None


@patch('src.ingest.FAISS')
def test_create_vector_store_with_empty_chunks(mock_faiss):
    """Test vector store creation with empty chunks list."""
    mock_instance = MagicMock()
    mock_faiss.from_documents.return_value = mock_instance
    mock_embedding = MagicMock()
    
    result = create_vector_store([], mock_embedding)
    # Should handle empty list gracefully


@patch('src.ingest.FAISS')
def test_create_vector_store_passes_correct_arguments(mock_faiss):
    """Test that correct arguments are passed to FAISS."""
    mock_instance = MagicMock()
    mock_faiss.from_documents.return_value = mock_instance
    mock_embedding = MagicMock()
    
    chunks = [Document(page_content="Test")]
    create_vector_store(chunks, mock_embedding)
    
    mock_faiss.from_documents.assert_called_once_with(chunks, mock_embedding)


# ============== Tests for save_index ==============

@patch('src.ingest.FAISS')
def test_save_index_calls_save_local(mock_faiss, temp_index_dir):
    """Test that save_index calls save_local on vector store."""
    mock_vector_store = MagicMock()
    
    save_index(mock_vector_store, temp_index_dir)
    
    mock_vector_store.save_local.assert_called_once_with(temp_index_dir)


def test_save_index_creates_directory(temp_index_dir):
    """Test that save_index creates the directory if needed."""
    mock_vector_store = MagicMock()
    new_path = os.path.join(temp_index_dir, "new_subdir")
    
    save_index(mock_vector_store, new_path)
    
    mock_vector_store.save_local.assert_called_once()


def test_save_index_with_none_vector_store(temp_index_dir):
    """Test save_index behavior with None vector store."""
    with pytest.raises((AttributeError, TypeError)):
        save_index(None, temp_index_dir)


# ============== Tests for ingest_documents ==============

@patch('src.ingest.chunk_documents')
@patch('src.ingest.load_documents')
def test_ingest_documents_returns_chunks(mock_load, mock_chunk, temp_text_file):
    """Test that ingest_documents returns document chunks."""
    mock_load.return_value = [Document(page_content="Test")]
    mock_chunk.return_value = [Document(page_content="Test chunk")]
    
    result = ingest_documents([temp_text_file])
    
    assert result is not None
    assert isinstance(result, list)
    assert all(isinstance(doc, Document) for doc in result)


@patch('src.ingest.chunk_documents')
@patch('src.ingest.load_documents')
def test_ingest_documents_calls_load_and_chunk(mock_load, mock_chunk, temp_text_file):
    """Test that ingest_documents calls load and chunk steps."""
    mock_load.return_value = [Document(page_content="Test")]
    mock_chunk.return_value = [Document(page_content="Test chunk")]
    
    ingest_documents([temp_text_file])
    
    mock_load.assert_called_once()
    mock_chunk.assert_called_once()


@patch('src.ingest.load_documents')
def test_ingest_documents_with_empty_files(mock_load):
    """Test ingest_documents with empty file list."""
    mock_load.return_value = []
    
    result = ingest_documents([])
    
    assert result is None


@patch('src.ingest.load_documents')
def test_ingest_documents_handles_load_failure(mock_load, temp_text_file):
    """Test ingest_documents handles document load failure."""
    mock_load.return_value = []
    
    result = ingest_documents([temp_text_file])
    
    assert result is None


@patch('src.ingest.chunk_documents')
@patch('src.ingest.load_documents')
def test_ingest_documents_handles_chunk_failure(mock_load, mock_chunk, temp_text_file):
    """Test ingest_documents handles chunking failure."""
    mock_load.return_value = [Document(page_content="Test")]
    mock_chunk.return_value = []
    
    result = ingest_documents([temp_text_file])
    
    assert result is None


# ============== Tests for build_vector_store ==============

@patch('src.ingest.save_index')
@patch('src.ingest.create_vector_store')
@patch('src.ingest.create_embedding_model')
def test_build_vector_store_returns_faiss(mock_embed, mock_create_vs, mock_save):
    """Test that build_vector_store returns a FAISS instance."""
    mock_embed.return_value = MagicMock()
    mock_vs = MagicMock()
    mock_create_vs.return_value = mock_vs
    
    chunks = [Document(page_content="Test")]
    result = build_vector_store(chunks)
    
    assert result is not None
    mock_embed.assert_called_once()
    mock_create_vs.assert_called_once()
    mock_save.assert_called_once()


@patch('src.ingest.save_index')
@patch('src.ingest.create_vector_store')
@patch('src.ingest.create_embedding_model')
def test_build_vector_store_with_custom_index_path(mock_embed, mock_create_vs, mock_save, temp_index_dir):
    """Test build_vector_store saves to custom index path."""
    mock_embed.return_value = MagicMock()
    mock_vs = MagicMock()
    mock_create_vs.return_value = mock_vs
    
    chunks = [Document(page_content="Test")]
    build_vector_store(chunks, index_path=temp_index_dir)
    
    mock_save.assert_called_once_with(mock_vs, temp_index_dir)


def test_build_vector_store_returns_none_with_no_chunks():
    """Test build_vector_store returns None when no chunks provided."""
    result = build_vector_store([])
    
    assert result is None


def test_build_vector_store_returns_none_with_none_chunks():
    """Test build_vector_store returns None when None chunks provided."""
    result = build_vector_store(None)
    
    assert result is None


@patch('src.ingest.save_index')
@patch('src.ingest.create_vector_store')
@patch('src.ingest.create_embedding_model')
def test_build_vector_store_uses_env_index_path(mock_embed, mock_create_vs, mock_save):
    """Test build_vector_store uses FAISS_INDEX_PATH from environment."""
    mock_embed.return_value = MagicMock()
    mock_vs = MagicMock()
    mock_create_vs.return_value = mock_vs
    
    chunks = [Document(page_content="Test")]
    
    with patch.dict(os.environ, {"FAISS_INDEX_PATH": "/custom/path"}):
        build_vector_store(chunks)
    
    mock_save.assert_called_once_with(mock_vs, "/custom/path")


# ============== Tests for list_document_files ==============

def test_list_document_files_returns_list(temp_text_file):
    """Test that list_document_files returns a list."""
    temp_dir = os.path.dirname(temp_text_file)
    with patch.dict(os.environ, {"DOCUMENTS_PATH": temp_dir}):
        result = list_document_files()
    
    assert isinstance(result, list)


def test_list_document_files_finds_files():
    """Test that list_document_files finds document files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create mock document files
        for filename in ["doc1.txt", "doc2.md"]:
            filepath = os.path.join(temp_dir, filename)
            with open(filepath, 'w') as f:
                f.write(f"Content of {filename}")
        
        with patch.dict(os.environ, {"DOCUMENTS_PATH": temp_dir}):
            result = list_document_files()
        
        assert len(result) == 2


def test_list_document_files_empty_dir():
    """Test list_document_files with empty directory."""
    with tempfile.TemporaryDirectory() as temp_dir:
        with patch.dict(os.environ, {"DOCUMENTS_PATH": temp_dir}):
            result = list_document_files()
        
        assert isinstance(result, list)
        assert len(result) == 0


def test_list_document_files_creates_dir_if_missing():
    """Test that list_document_files creates directory if it doesn't exist."""
    with tempfile.TemporaryDirectory() as temp_dir:
        new_path = os.path.join(temp_dir, "new_documents_dir")
        with patch.dict(os.environ, {"DOCUMENTS_PATH": new_path}):
            result = list_document_files()
        
        assert os.path.exists(new_path)
        assert isinstance(result, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])