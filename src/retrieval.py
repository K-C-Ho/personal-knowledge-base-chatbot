"""
Retrieval module for RAG.
Handles querying the FAISS index and returning relevant context.
"""

import os
import uuid
from collections import defaultdict
from langchain_community.retrievers import BM25Retriever
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.documents import Document
from langchain_core.language_models import BaseLLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import OllamaLLM
from src.ingest import list_document_files, ingest_documents, build_vector_store
from src.prompts import format_docs_for_context, create_cot_chat_prompt
from src.session import get_session_history


def build_bm25_retriever(chunks: list[Document], k: int = None) -> BM25Retriever:
    """
    Build a BM25 retriever from document chunks.
    """
    if not chunks:
        print("No document chunks provided. Exiting.")
        return None
    
    if k is None:
        print("RETRIEVAL_K not set. Exiting.")
        return None

    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = k
    return retriever


def rrf_merge(inputs: dict[str, list[Document]], k: int = None) -> list[Document]:
    """
    Reciprocal Rank Fusion (RRF) to merge multiple retrieval results.

    Args:
        inputs: Dict of retriever name to list of Document objects
        k: RRF parameter to control score scaling
    
    Returns:
        Merged list of Document objects
    """
    scores = defaultdict(float)
    rank = 1
    for retriever_name, docs in inputs.items():
        for doc in docs:
            scores[doc.page_content] += 1 / (rank + 60)
            rank += 1
    sorted_docs = sorted(scores, key=scores.get, reverse=True)

    if k is None:
        k = int(os.getenv("RETRIEVAL_K", "5"))
    return [Document(page_content=d) for d in sorted_docs[:k]]


def load_llm():
    """Load the Ollama LLM."""
    model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    return OllamaLLM(model=model)


def build_cot_chain_with_history(
    document_files: list[str] = None,
    k: int = None,
    llm: BaseLLM = None,
    session_id: str = None,
    max_history_length: int = None,
) -> tuple[RunnableWithMessageHistory, str]:
    """
    Build a Chain-of-Thought (CoT) RAG chain with automatic message history management.
    
    This chain uses RunnableWithMessageHistory to automatically manage conversation
    history across multiple invocations. History is stored in-memory and can be
    limited to prevent token overflow.
    
    Args:
        document_files: List of document file paths to ingest. If None,
                       uses list_document_files() to auto-detect.
        k: Number of documents to retrieve. Defaults to RETRIEVAL_K env var or 5.
        llm: Language model instance. If None, loads default Ollama model.
        session_id: Unique identifier for the conversation. If None,
                   auto-generates a UUID.
        max_history_length: Maximum number of messages to keep in history.
                           Defaults to MAX_HISTORY_LENGTH env var or 20.
    
    Returns:
        Tuple of (chain_with_history, session_id):
        - chain_with_history: LCEL chain with automatic history management
        - session_id: The session ID (provided or auto-generated)
        Returns (None, None) if document ingestion fails.
    
    Example:
        >>> chain, session_id = build_cot_chain_with_history(["doc.txt"])
        >>> # First question
        >>> result1 = chain.invoke(
        ...     {"question": "What is AI?"},
        ...     config={"configurable": {"session_id": session_id}}
        ... )
        >>> # Follow-up question (history is automatic)
        >>> result2 = chain.invoke(
        ...     {"question": "When was it invented?"},
        ...     config={"configurable": {"session_id": session_id}}
        ... )
        >>> # Clear history when done
        >>> clear_session_history(session_id)
    """
    # Generate session ID if not provided
    if session_id is None:
        session_id = str(uuid.uuid4())

    # Set max history length
    if max_history_length is None:
        max_history_length = int(os.getenv("MAX_HISTORY_LENGTH", "20"))


    if document_files is None:
        document_files = list_document_files()
    chunks = ingest_documents(document_files)
    if chunks is None:
        return None, None

    vector_store = build_vector_store(chunks)
    if vector_store is None:
        return None, None

    # Set up retrievers
    retrievers = []
    if k is None:
        k = int(os.getenv("RETRIEVAL_K", "5"))

    retriever_faiss = vector_store.as_retriever(search_kwargs={"k": k * 3})
    retrievers.append(("FAISS", retriever_faiss))

    retriever_bm25 = build_bm25_retriever(chunks, k * 3)
    retrievers.append(("BM25", retriever_bm25))

    # Load LLM
    if llm is None:
        llm = load_llm()

    # Create CoT prompt with chat history support
    prompt = create_cot_chat_prompt()

    def retrieve_and_format(inputs: dict) -> dict:
        """Retrieve documents and format context."""
        question = inputs["question"]

        # Retrieve relevant documents
        retrieved_docs: dict[str, list[Document]] = {}
        for name, retriever in retrievers:
            input_docs = []
            input_docs = retriever.invoke(question)
            retrieved_docs[name] = input_docs
        docs = rrf_merge(retrieved_docs, k=k)

        context = format_docs_for_context(docs)

        return {
            "context": context,
            "question": question,
        }

    # Build the base chain (without history handling)
    base_chain = (
        RunnableLambda(retrieve_and_format)
        | prompt
        | llm
        | StrOutputParser()
    )

    # Create a session history getter with max length enforcement
    def get_session_history_with_limit(sess_id: str) -> BaseChatMessageHistory:
        return get_session_history(sess_id, max_messages=max_history_length)

    # Wrap with message history
    chain_with_history = RunnableWithMessageHistory(
        base_chain,
        get_session_history_with_limit,
        input_messages_key="question",
        history_messages_key="chat_history",
    )

    return chain_with_history, session_id
