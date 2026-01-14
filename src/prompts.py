"""
Prompt templates and engineering utilities.
"""

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on provided documents.
Follow these guidelines:
1. Answer based on the provided context.
2. If the context doesn't contain relevant information, say "I don't have information about that."
3. Think step-by-step before answering.
4. Be concise and clear.
"""

RAG_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on provided documents.
Follow these guidelines:
1. Answer based on the provided context.
2. If the context doesn't contain relevant information, say "I don't have information about that."
3. Be concise and clear.
4. Use the conversation history for context when relevant.
"""

COT_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using step-by-step reasoning.
Follow these guidelines:
1. Think through the problem step by step.
2. Use the provided context to support your reasoning.
3. Clearly explain your thought process.
4. Provide a final answer after your reasoning.
"""

RAG_PROMPT_TEMPLATE = """Given the following context from personal documents, answer the question.

Context:
{context}

Question: {question}

Answer:"""

RAG_USER_PROMPT_TEMPLATE = """Context from documents:
{context}

Based on the above context, please answer the following question:
{question}"""

COT_USER_PROMPT_TEMPLATE = """Context from documents:
{context}

Let's think step by step to answer the following question:
{question}

Step-by-step reasoning:"""

FEW_SHOT_EXAMPLES = [
    {
        "question": "What is the main topic of the documents?",
        "answer": "Based on the documents, the main topic appears to be... [answer based on context]"
    },
    {
        "question": "Can you find specific information about X?",
        "answer": "Yes, the documents mention that X is... [answer based on context]"
    },
]

COT_PROMPT = """Let's think step by step:
1. First, identify the key terms in the question.
2. Search the context for relevant information.
3. Synthesize an answer based on what was found.
4. Review the answer for accuracy and completeness.

Question: {question}
Context: {context}

Step-by-step reasoning:"""


def get_system_prompt() -> str:
    """Return the system prompt."""
    return SYSTEM_PROMPT


def get_rag_prompt(context: str, question: str) -> str:
    """Format a RAG prompt with context and question."""
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)


def get_cot_prompt(context: str, question: str) -> str:
    """Format a chain-of-thought prompt."""
    return COT_PROMPT.format(context=context, question=question)


def format_docs_for_context(docs: list[Document]) -> str:
    """Format list of Document objects into a single string."""
    if not docs:
        return "No relevant documents found."
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def get_rag_system_message() -> SystemMessage:
    """Return the RAG system prompt as a LangChain SystemMessage."""
    return SystemMessage(content=RAG_SYSTEM_PROMPT)


def get_cot_system_message() -> SystemMessage:
    """Return the CoT system prompt as a LangChain SystemMessage."""
    return SystemMessage(content=COT_SYSTEM_PROMPT)


def get_rag_user_message(context: str, question: str) -> HumanMessage:
    """Format a RAG user prompt as a LangChain HumanMessage."""
    content = RAG_USER_PROMPT_TEMPLATE.format(context=context, question=question)
    return HumanMessage(content=content)


def get_cot_user_message(context: str, question: str) -> HumanMessage:
    """Format a CoT user prompt as a LangChain HumanMessage."""
    content = COT_USER_PROMPT_TEMPLATE.format(context=context, question=question)
    return HumanMessage(content=content)


def format_chat_history(history: list[tuple[str, str]]) -> list[BaseMessage]:
    """
    Format chat history as a list of LangChain messages.
    
    Args:
        history: List of (user_message, assistant_message) tuples.
        
    Returns:
        List of HumanMessage and AIMessage objects.
    """
    messages = []
    for user_msg, assistant_msg in history:
        messages.append(HumanMessage(content=user_msg))
        messages.append(AIMessage(content=assistant_msg))
    return messages


def format_chat_history_to_string(history: list[tuple[str, str]]) -> str:
    """
    Format chat history as a string for debugging/logging.
    
    Args:
        history: List of (user_message, assistant_message) tuples.
        
    Returns:
        Formatted string representation of the chat history.
    """
    if not history:
        return ""

    lines = ["[Previous Conversation]"]
    for user_msg, assistant_msg in history:
        lines.append(f"Human: {user_msg}")
        lines.append(f"AI: {assistant_msg}")
    lines.append("[End of Previous Conversation]")

    return "\n".join(lines)


def create_rag_chat_prompt() -> ChatPromptTemplate:
    """
    Create a ChatPromptTemplate for RAG with chat history support.
    
    Returns:
        ChatPromptTemplate configured for RAG with history.
    """
    return ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", RAG_USER_PROMPT_TEMPLATE),
    ])


def create_cot_chat_prompt() -> ChatPromptTemplate:
    """
    Create a ChatPromptTemplate for CoT with chat history support.
    
    Returns:
        ChatPromptTemplate configured for CoT with history.
    """
    return ChatPromptTemplate.from_messages([
        ("system", COT_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", COT_USER_PROMPT_TEMPLATE),
    ])


def build_rag_messages(
    context: str,
    question: str,
    chat_history: list[tuple[str, str]] | None = None
) -> list[BaseMessage]:
    """
    Build a complete list of messages for RAG query.
    
    Args:
        context: Retrieved document context.
        question: User's question.
        chat_history: Optional list of (user_message, assistant_message) tuples.
        
    Returns:
        List of messages including system, history, and user message.
    """
    messages = [get_rag_system_message()]

    if chat_history:
        messages.extend(format_chat_history(chat_history))

    messages.append(get_rag_user_message(context, question))

    return messages


def build_cot_messages(
    context: str,
    question: str,
    chat_history: list[tuple[str, str]] | None = None
) -> list[BaseMessage]:
    """
    Build a complete list of messages for CoT query.
    
    Args:
        context: Retrieved document context.
        question: User's question.
        chat_history: Optional list of (user_message, assistant_message) tuples.
        
    Returns:
        List of messages including system, history, and user message.
    """
    messages = [get_cot_system_message()]

    if chat_history:
        messages.extend(format_chat_history(chat_history))

    messages.append(get_cot_user_message(context, question))

    return messages
