"""
Document ingestion and indexing module.
Handles loading, chunking, embedding, and storing documents in FAISS.
"""

import os
from pathlib import Path
from torch import cuda
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Set device for embeddings: use CUDA if available, otherwise CPU
DEVICE = "cuda" if cuda.is_available() else "cpu"


def list_document_files() -> list[str]:
    """List all document file paths in the documents directory."""
    document_files = []
    documents_path = os.getenv("DOCUMENTS_PATH", "./data/documents")
    os.makedirs(documents_path, exist_ok=True)

    for _, _, files in os.walk(documents_path):
        for file in files:
            file_path = os.path.join(documents_path, file)
            document_files.append(file_path)

    print(f"Found {len(document_files)} files in '{documents_path}'.")
    print(f"File paths: {document_files}")
    return document_files


def load_documents(document_files: list[str]) -> list[Document]:
    """
    Load documents from file paths.
    Supports .pdf, .txt, .md files.
    """
    documents = []
    for doc_file in document_files:
        if not Path(doc_file).exists():
            print(f"Warning: {doc_file} not found.")
            continue

        if doc_file.endswith(".pdf"):
            loader = PyPDFLoader(doc_file)
        elif doc_file.endswith((".txt", ".md")):
            loader = TextLoader(doc_file)
        else:
            print(f"Skipping unsupported file type: {doc_file}")
            continue

        try:
            docs = loader.load()
            documents.extend(docs)
            print(f"Loaded {len(docs)} pages from {doc_file}")
        except Exception as e:
            print(f"Error loading {doc_file}: {e}")

    return documents


def get_chunk_settings() -> tuple[int, int]:
    """Load chunk settings from environment."""
    chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "100"))
    return chunk_size, chunk_overlap


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split documents into chunks with overlap."""
    chunk_size, chunk_overlap = get_chunk_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks from {len(documents)} documents.")
    return chunks


def ingest_documents(document_files: list[str]) -> list[Document]:
    """
    Main ingestion pipeline: load → chunk → embed → save.
    """
    documents = load_documents(document_files)
    if not documents:
        print("No documents loaded. Exiting.")
        return None

    chunks = chunk_documents(documents)
    if not chunks:
        print("No document chunks created. Exiting.")
        return None

    return chunks


def create_embedding_model() -> HuggingFaceEmbeddings:
    """Initialize and return the embedding model."""
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": DEVICE},  # Use GPU if available ("cpu" otherwise)
        encode_kwargs={"normalize_embeddings": True}  # Often improves similarity scores
    )
    return embedding_model


def create_vector_store(chunks: list[Document], embedding_model: Embeddings) -> FAISS:
    """Create a FAISS vector store from document chunks and embedding model."""
    vector_store = FAISS.from_documents(chunks, embedding_model)
    print(f"Created FAISS index with {len(chunks)} vectors using device: {DEVICE}.")
    return vector_store


def save_index(vector_store: FAISS, index_path: str) -> None:
    """Save FAISS index to disk."""
    vector_store.save_local(index_path)
    print(f"Index saved to {index_path}")


def build_vector_store(chunks: list[Document], index_path: str = None) -> FAISS:
    """Build and save the FAISS vector store from document chunks."""
    if not chunks:
        print("No document chunks provided. Exiting.")
        return None

    if index_path is None:
        index_path = os.getenv("FAISS_INDEX_PATH", "./data/faiss_index")

    embedding_model = create_embedding_model()
    vector_store = create_vector_store(chunks, embedding_model)
    save_index(vector_store, index_path)
    return vector_store
