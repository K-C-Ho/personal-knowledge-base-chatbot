"""
Unit tests for prompts module.
"""
import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate

from src.prompts import (
    get_system_prompt,
    get_rag_prompt,
    get_cot_prompt,
    format_docs_for_context,
    SYSTEM_PROMPT,
    RAG_PROMPT_TEMPLATE,
    COT_PROMPT,
    FEW_SHOT_EXAMPLES,
    RAG_SYSTEM_PROMPT,
    COT_SYSTEM_PROMPT,
    RAG_USER_PROMPT_TEMPLATE,
    COT_USER_PROMPT_TEMPLATE,
    get_rag_system_message,
    get_cot_system_message,
    get_rag_user_message,
    get_cot_user_message,
    format_chat_history,
    format_chat_history_to_string,
    create_rag_chat_prompt,
    create_cot_chat_prompt,
    build_rag_messages,
    build_cot_messages,
)


# ============== Tests for get_system_prompt ==============

def test_get_system_prompt_returns_string():
    """Test that system prompt is returned as string."""
    prompt = get_system_prompt()
    assert isinstance(prompt, str)


def test_get_system_prompt_not_empty():
    """Test that system prompt is not empty."""
    prompt = get_system_prompt()
    assert len(prompt) > 0


def test_get_system_prompt_returns_constant():
    """Test that system prompt returns the SYSTEM_PROMPT constant."""
    prompt = get_system_prompt()
    assert prompt == SYSTEM_PROMPT


def test_get_system_prompt_contains_guidelines():
    """Test that system prompt contains expected guidelines."""
    prompt = get_system_prompt()
    assert "helpful assistant" in prompt.lower()


def test_get_system_prompt_idempotent():
    """Test that multiple calls return the same result."""
    prompt1 = get_system_prompt()
    prompt2 = get_system_prompt()
    assert prompt1 == prompt2


# ============== Tests for get_rag_prompt ==============

def test_get_rag_prompt_returns_string():
    """Test that RAG prompt is returned as string."""
    prompt = get_rag_prompt("context", "question")
    assert isinstance(prompt, str)


def test_get_rag_prompt_not_empty():
    """Test that RAG prompt is not empty."""
    prompt = get_rag_prompt("context", "question")
    assert len(prompt) > 0


def test_get_rag_prompt_contains_context():
    """Test that RAG prompt contains the provided context."""
    context = "This is my test context about AI."
    prompt = get_rag_prompt(context, "question")
    assert context in prompt


def test_get_rag_prompt_contains_question():
    """Test that RAG prompt contains the provided question."""
    question = "What is artificial intelligence?"
    prompt = get_rag_prompt("context", question)
    assert question in prompt


def test_get_rag_prompt_with_empty_context():
    """Test RAG prompt with empty context."""
    prompt = get_rag_prompt("", "What is AI?")
    assert isinstance(prompt, str)
    assert "What is AI?" in prompt


def test_get_rag_prompt_with_empty_question():
    """Test RAG prompt with empty question."""
    prompt = get_rag_prompt("Some context", "")
    assert isinstance(prompt, str)
    assert "Some context" in prompt


def test_get_rag_prompt_with_both_empty():
    """Test RAG prompt with both context and question empty."""
    prompt = get_rag_prompt("", "")
    assert isinstance(prompt, str)


def test_get_rag_prompt_with_special_characters():
    """Test RAG prompt with special characters in input."""
    context = "Special chars: !@#$%^&*()_+-=[]{}|;':\",./<>?"
    question = "What about <script>alert('xss')</script>?"
    prompt = get_rag_prompt(context, question)
    assert context in prompt
    assert question in prompt


def test_get_rag_prompt_with_unicode():
    """Test RAG prompt with unicode characters."""
    context = "Unicode: 你好世界 🌍 émojis"
    question = "What about 日本語?"
    prompt = get_rag_prompt(context, question)
    assert context in prompt
    assert question in prompt


def test_get_rag_prompt_with_newlines():
    """Test RAG prompt with newlines in input."""
    context = "Line 1\nLine 2\nLine 3"
    question = "Multi\nline\nquestion?"
    prompt = get_rag_prompt(context, question)
    assert "Line 1" in prompt
    assert "Line 2" in prompt


def test_get_rag_prompt_with_long_context():
    """Test RAG prompt with very long context."""
    context = "A" * 10000
    prompt = get_rag_prompt(context, "question")
    assert context in prompt


def test_get_rag_prompt_with_long_question():
    """Test RAG prompt with very long question."""
    question = "B" * 1000
    prompt = get_rag_prompt("context", question)
    assert question in prompt


def test_get_rag_prompt_preserves_formatting():
    """Test that RAG prompt preserves input formatting."""
    context = "  indented\n\ttabbed"
    prompt = get_rag_prompt(context, "question")
    assert "  indented" in prompt
    assert "\ttabbed" in prompt


# ============== Tests for get_cot_prompt ==============

def test_get_cot_prompt_returns_string():
    """Test that CoT prompt is returned as string."""
    prompt = get_cot_prompt("context", "question")
    assert isinstance(prompt, str)


def test_get_cot_prompt_not_empty():
    """Test that CoT prompt is not empty."""
    prompt = get_cot_prompt("context", "question")
    assert len(prompt) > 0


def test_get_cot_prompt_contains_context():
    """Test that CoT prompt contains the provided context."""
    context = "Chain of thought context here."
    prompt = get_cot_prompt(context, "question")
    assert context in prompt


def test_get_cot_prompt_contains_question():
    """Test that CoT prompt contains the provided question."""
    question = "What is the reasoning process?"
    prompt = get_cot_prompt("context", question)
    assert question in prompt


def test_get_cot_prompt_contains_step_by_step():
    """Test that CoT prompt contains step-by-step instructions."""
    prompt = get_cot_prompt("context", "question")
    assert "step" in prompt.lower()


def test_get_cot_prompt_with_empty_context():
    """Test CoT prompt with empty context."""
    prompt = get_cot_prompt("", "What is AI?")
    assert isinstance(prompt, str)


def test_get_cot_prompt_with_empty_question():
    """Test CoT prompt with empty question."""
    prompt = get_cot_prompt("Some context", "")
    assert isinstance(prompt, str)


def test_get_cot_prompt_with_both_empty():
    """Test CoT prompt with both context and question empty."""
    prompt = get_cot_prompt("", "")
    assert isinstance(prompt, str)


def test_get_cot_prompt_with_special_characters():
    """Test CoT prompt with special characters."""
    context = "Chars: @#$%^&*()"
    question = "What about {}[]?"
    prompt = get_cot_prompt(context, question)
    assert context in prompt
    assert question in prompt


def test_get_cot_prompt_with_unicode():
    """Test CoT prompt with unicode characters."""
    context = "Unicode: 中文 🎉"
    question = "Quel est le résultat?"
    prompt = get_cot_prompt(context, question)
    assert context in prompt
    assert question in prompt


def test_get_cot_prompt_different_from_rag():
    """Test that CoT prompt is different from RAG prompt."""
    cot_prompt = get_cot_prompt("context", "question")
    rag_prompt = get_rag_prompt("context", "question")
    assert cot_prompt != rag_prompt


# ============== Tests for format_docs_for_context ==============

def test_format_docs_for_context_returns_string():
    """Test that format_docs_for_context returns a string."""
    docs = [Document(page_content="Test content")]
    result = format_docs_for_context(docs)
    assert isinstance(result, str)


def test_format_docs_for_context_with_single_doc():
    """Test formatting a single document."""
    docs = [Document(page_content="Single document content")]
    result = format_docs_for_context(docs)
    assert "Single document content" in result


def test_format_docs_for_context_with_multiple_docs():
    """Test formatting multiple documents."""
    docs = [
        Document(page_content="First document"),
        Document(page_content="Second document"),
        Document(page_content="Third document"),
    ]
    result = format_docs_for_context(docs)
    assert "First document" in result
    assert "Second document" in result
    assert "Third document" in result


def test_format_docs_for_context_with_empty_list():
    """Test formatting an empty document list."""
    result = format_docs_for_context([])
    assert isinstance(result, str)
    assert "no relevant" in result.lower()


def test_format_docs_for_context_contains_separator():
    """Test that multiple docs are separated."""
    docs = [
        Document(page_content="Doc 1"),
        Document(page_content="Doc 2"),
    ]
    result = format_docs_for_context(docs)
    assert "---" in result or "\n" in result


def test_format_docs_for_context_with_empty_content():
    """Test formatting documents with empty content."""
    docs = [Document(page_content="")]
    result = format_docs_for_context(docs)
    assert isinstance(result, str)


def test_format_docs_for_context_with_whitespace_content():
    """Test formatting documents with whitespace only."""
    docs = [Document(page_content="   \n\t   ")]
    result = format_docs_for_context(docs)
    assert isinstance(result, str)


def test_format_docs_for_context_with_special_characters():
    """Test formatting documents with special characters."""
    docs = [Document(page_content="Special: !@#$%^&*()")]
    result = format_docs_for_context(docs)
    assert "Special: !@#$%^&*()" in result


def test_format_docs_for_context_with_unicode():
    """Test formatting documents with unicode."""
    docs = [Document(page_content="Unicode: 你好 🌍")]
    result = format_docs_for_context(docs)
    assert "Unicode: 你好 🌍" in result


def test_format_docs_for_context_with_newlines():
    """Test formatting documents with newlines."""
    docs = [Document(page_content="Line 1\nLine 2\nLine 3")]
    result = format_docs_for_context(docs)
    assert "Line 1" in result
    assert "Line 2" in result


def test_format_docs_for_context_with_long_content():
    """Test formatting documents with very long content."""
    long_content = "A" * 10000
    docs = [Document(page_content=long_content)]
    result = format_docs_for_context(docs)
    assert long_content in result


def test_format_docs_for_context_preserves_order():
    """Test that document order is preserved."""
    docs = [
        Document(page_content="FIRST"),
        Document(page_content="SECOND"),
        Document(page_content="THIRD"),
    ]
    result = format_docs_for_context(docs)
    first_pos = result.find("FIRST")
    second_pos = result.find("SECOND")
    third_pos = result.find("THIRD")
    assert first_pos < second_pos < third_pos


def test_format_docs_for_context_with_metadata():
    """Test formatting documents that have metadata."""
    docs = [Document(page_content="Content", metadata={"source": "test.txt"})]
    result = format_docs_for_context(docs)
    assert "Content" in result


# ============== Tests for Constants ==============

def test_system_prompt_constant_exists():
    """Test that SYSTEM_PROMPT constant exists."""
    assert SYSTEM_PROMPT is not None
    assert isinstance(SYSTEM_PROMPT, str)


def test_rag_prompt_template_constant_exists():
    """Test that RAG_PROMPT_TEMPLATE constant exists."""
    assert RAG_PROMPT_TEMPLATE is not None
    assert isinstance(RAG_PROMPT_TEMPLATE, str)


def test_rag_prompt_template_has_placeholders():
    """Test that RAG_PROMPT_TEMPLATE has required placeholders."""
    assert "{context}" in RAG_PROMPT_TEMPLATE
    assert "{question}" in RAG_PROMPT_TEMPLATE


def test_cot_prompt_constant_exists():
    """Test that COT_PROMPT constant exists."""
    assert COT_PROMPT is not None
    assert isinstance(COT_PROMPT, str)


def test_cot_prompt_has_placeholders():
    """Test that COT_PROMPT has required placeholders."""
    assert "{context}" in COT_PROMPT
    assert "{question}" in COT_PROMPT


def test_few_shot_examples_constant_exists():
    """Test that FEW_SHOT_EXAMPLES constant exists."""
    assert FEW_SHOT_EXAMPLES is not None
    assert isinstance(FEW_SHOT_EXAMPLES, list)


def test_few_shot_examples_structure():
    """Test that FEW_SHOT_EXAMPLES has correct structure."""
    assert len(FEW_SHOT_EXAMPLES) > 0
    for example in FEW_SHOT_EXAMPLES:
        assert isinstance(example, dict)
        assert "question" in example
        assert "answer" in example


def test_rag_system_prompt_constant_exists():
    """Test that RAG_SYSTEM_PROMPT constant exists."""
    assert RAG_SYSTEM_PROMPT is not None
    assert isinstance(RAG_SYSTEM_PROMPT, str)


def test_cot_system_prompt_constant_exists():
    """Test that COT_SYSTEM_PROMPT constant exists."""
    assert COT_SYSTEM_PROMPT is not None
    assert isinstance(COT_SYSTEM_PROMPT, str)


def test_rag_user_prompt_template_constant_exists():
    """Test that RAG_USER_PROMPT_TEMPLATE constant exists."""
    assert RAG_USER_PROMPT_TEMPLATE is not None
    assert isinstance(RAG_USER_PROMPT_TEMPLATE, str)


def test_rag_user_prompt_template_has_placeholders():
    """Test that RAG_USER_PROMPT_TEMPLATE has required placeholders."""
    assert "{context}" in RAG_USER_PROMPT_TEMPLATE
    assert "{question}" in RAG_USER_PROMPT_TEMPLATE


def test_cot_user_prompt_template_constant_exists():
    """Test that COT_USER_PROMPT_TEMPLATE constant exists."""
    assert COT_USER_PROMPT_TEMPLATE is not None
    assert isinstance(COT_USER_PROMPT_TEMPLATE, str)


def test_cot_user_prompt_template_has_placeholders():
    """Test that COT_USER_PROMPT_TEMPLATE has required placeholders."""
    assert "{context}" in COT_USER_PROMPT_TEMPLATE
    assert "{question}" in COT_USER_PROMPT_TEMPLATE


# ============== Tests for get_rag_system_message ==============

def test_get_rag_system_message_returns_system_message():
    """Test that get_rag_system_message returns a SystemMessage."""
    result = get_rag_system_message()
    assert isinstance(result, SystemMessage)


def test_get_rag_system_message_content_not_empty():
    """Test that RAG system message content is not empty."""
    result = get_rag_system_message()
    assert len(result.content) > 0


def test_get_rag_system_message_contains_guidelines():
    """Test that RAG system message contains guidelines."""
    result = get_rag_system_message()
    assert "helpful assistant" in result.content.lower()


def test_get_rag_system_message_idempotent():
    """Test that multiple calls return equivalent messages."""
    result1 = get_rag_system_message()
    result2 = get_rag_system_message()
    assert result1.content == result2.content


# ============== Tests for get_cot_system_message ==============

def test_get_cot_system_message_returns_system_message():
    """Test that get_cot_system_message returns a SystemMessage."""
    result = get_cot_system_message()
    assert isinstance(result, SystemMessage)


def test_get_cot_system_message_content_not_empty():
    """Test that CoT system message content is not empty."""
    result = get_cot_system_message()
    assert len(result.content) > 0


def test_get_cot_system_message_contains_step_by_step():
    """Test that CoT system message mentions step-by-step."""
    result = get_cot_system_message()
    assert "step" in result.content.lower()


def test_get_cot_system_message_different_from_rag():
    """Test that CoT system message is different from RAG."""
    cot = get_cot_system_message()
    rag = get_rag_system_message()
    assert cot.content != rag.content


# ============== Tests for get_rag_user_message ==============

def test_get_rag_user_message_returns_human_message():
    """Test that get_rag_user_message returns a HumanMessage."""
    result = get_rag_user_message("context", "question")
    assert isinstance(result, HumanMessage)


def test_get_rag_user_message_contains_context():
    """Test that RAG user message contains the context."""
    result = get_rag_user_message("my test context", "question")
    assert "my test context" in result.content


def test_get_rag_user_message_contains_question():
    """Test that RAG user message contains the question."""
    result = get_rag_user_message("context", "my test question")
    assert "my test question" in result.content


def test_get_rag_user_message_with_empty_context():
    """Test RAG user message with empty context."""
    result = get_rag_user_message("", "question")
    assert isinstance(result, HumanMessage)


def test_get_rag_user_message_with_empty_question():
    """Test RAG user message with empty question."""
    result = get_rag_user_message("context", "")
    assert isinstance(result, HumanMessage)


def test_get_rag_user_message_with_unicode():
    """Test RAG user message with unicode characters."""
    result = get_rag_user_message("中文内容", "日本語の質問")
    assert "中文内容" in result.content
    assert "日本語の質問" in result.content


def test_get_rag_user_message_with_special_characters():
    """Test RAG user message with special characters."""
    result = get_rag_user_message("!@#$%", "^&*()")
    assert "!@#$%" in result.content
    assert "^&*()" in result.content


# ============== Tests for get_cot_user_message ==============

def test_get_cot_user_message_returns_human_message():
    """Test that get_cot_user_message returns a HumanMessage."""
    result = get_cot_user_message("context", "question")
    assert isinstance(result, HumanMessage)


def test_get_cot_user_message_contains_context():
    """Test that CoT user message contains the context."""
    result = get_cot_user_message("my cot context", "question")
    assert "my cot context" in result.content


def test_get_cot_user_message_contains_question():
    """Test that CoT user message contains the question."""
    result = get_cot_user_message("context", "my cot question")
    assert "my cot question" in result.content


def test_get_cot_user_message_contains_step_by_step():
    """Test that CoT user message contains step-by-step instruction."""
    result = get_cot_user_message("context", "question")
    assert "step" in result.content.lower()


def test_get_cot_user_message_different_from_rag():
    """Test that CoT user message is different from RAG user message."""
    cot = get_cot_user_message("context", "question")
    rag = get_rag_user_message("context", "question")
    assert cot.content != rag.content


def test_get_cot_user_message_with_empty_inputs():
    """Test CoT user message with empty inputs."""
    result = get_cot_user_message("", "")
    assert isinstance(result, HumanMessage)


def test_get_cot_user_message_with_unicode():
    """Test CoT user message with unicode."""
    result = get_cot_user_message("émojis 🎉", "¿Pregunta?")
    assert "émojis 🎉" in result.content
    assert "¿Pregunta?" in result.content


# ============== Tests for format_chat_history ==============

def test_format_chat_history_returns_list():
    """Test that format_chat_history returns a list."""
    history = [("Hello", "Hi there!")]
    result = format_chat_history(history)
    assert isinstance(result, list)


def test_format_chat_history_returns_base_messages():
    """Test that format_chat_history returns BaseMessage objects."""
    history = [("Hello", "Hi there!")]
    result = format_chat_history(history)
    assert all(isinstance(msg, BaseMessage) for msg in result)


def test_format_chat_history_creates_human_and_ai_messages():
    """Test that format_chat_history creates correct message types."""
    history = [("User message", "AI response")]
    result = format_chat_history(history)
    assert len(result) == 2
    assert isinstance(result[0], HumanMessage)
    assert isinstance(result[1], AIMessage)


def test_format_chat_history_preserves_content():
    """Test that format_chat_history preserves message content."""
    history = [("Hello", "Hi there!")]
    result = format_chat_history(history)
    assert result[0].content == "Hello"
    assert result[1].content == "Hi there!"


def test_format_chat_history_with_multiple_turns():
    """Test format_chat_history with multiple conversation turns."""
    history = [
        ("First question", "First answer"),
        ("Second question", "Second answer"),
        ("Third question", "Third answer"),
    ]
    result = format_chat_history(history)
    assert len(result) == 6


def test_format_chat_history_with_empty_list():
    """Test format_chat_history with empty history."""
    result = format_chat_history([])
    assert isinstance(result, list)
    assert len(result) == 0


def test_format_chat_history_preserves_order():
    """Test that format_chat_history preserves conversation order."""
    history = [
        ("First", "Response 1"),
        ("Second", "Response 2"),
    ]
    result = format_chat_history(history)
    assert result[0].content == "First"
    assert result[1].content == "Response 1"
    assert result[2].content == "Second"
    assert result[3].content == "Response 2"


def test_format_chat_history_with_unicode():
    """Test format_chat_history with unicode content."""
    history = [("你好", "こんにちは")]
    result = format_chat_history(history)
    assert result[0].content == "你好"
    assert result[1].content == "こんにちは"


def test_format_chat_history_with_special_characters():
    """Test format_chat_history with special characters."""
    history = [("!@#$%", "^&*()")]
    result = format_chat_history(history)
    assert result[0].content == "!@#$%"
    assert result[1].content == "^&*()"


def test_format_chat_history_with_long_messages():
    """Test format_chat_history with long messages."""
    long_user = "A" * 5000
    long_ai = "B" * 5000
    history = [(long_user, long_ai)]
    result = format_chat_history(history)
    assert result[0].content == long_user
    assert result[1].content == long_ai


def test_format_chat_history_with_newlines():
    """Test format_chat_history with newlines in content."""
    history = [("Line1\nLine2", "Response\nwith\nnewlines")]
    result = format_chat_history(history)
    assert "Line1\nLine2" == result[0].content
    assert "Response\nwith\nnewlines" == result[1].content


def test_format_chat_history_with_empty_messages():
    """Test format_chat_history with empty message content."""
    history = [("", "")]
    result = format_chat_history(history)
    assert len(result) == 2
    assert result[0].content == ""
    assert result[1].content == ""


# ============== Tests for format_chat_history_to_string ==============

def test_format_chat_history_to_string_returns_string():
    """Test that format_chat_history_to_string returns a string."""
    history = [("Hello", "Hi there!")]
    result = format_chat_history_to_string(history)
    assert isinstance(result, str)


def test_format_chat_history_to_string_contains_labels():
    """Test that string format contains Human/AI labels."""
    history = [("Hello", "Hi there!")]
    result = format_chat_history_to_string(history)
    assert "Human:" in result
    assert "AI:" in result


def test_format_chat_history_to_string_contains_content():
    """Test that string format contains message content."""
    history = [("User question", "Bot answer")]
    result = format_chat_history_to_string(history)
    assert "User question" in result
    assert "Bot answer" in result


def test_format_chat_history_to_string_with_empty_list():
    """Test format_chat_history_to_string with empty history."""
    result = format_chat_history_to_string([])
    assert isinstance(result, str)
    assert result == ""


def test_format_chat_history_to_string_has_separators():
    """Test that string format has conversation separators."""
    history = [("Hello", "Hi")]
    result = format_chat_history_to_string(history)
    assert "[Previous Conversation]" in result
    assert "[End of Previous Conversation]" in result


def test_format_chat_history_to_string_with_multiple_turns():
    """Test format_chat_history_to_string with multiple turns."""
    history = [
        ("Q1", "A1"),
        ("Q2", "A2"),
    ]
    result = format_chat_history_to_string(history)
    assert "Q1" in result
    assert "A1" in result
    assert "Q2" in result
    assert "A2" in result


def test_format_chat_history_to_string_with_unicode():
    """Test format_chat_history_to_string with unicode."""
    history = [("你好", "Hello")]
    result = format_chat_history_to_string(history)
    assert "你好" in result


def test_format_chat_history_to_string_with_newlines():
    """Test format_chat_history_to_string with newlines."""
    history = [("Line1\nLine2", "Response")]
    result = format_chat_history_to_string(history)
    assert "Line1" in result
    assert "Line2" in result


# ============== Tests for create_rag_chat_prompt ==============

def test_create_rag_chat_prompt_returns_chat_prompt_template():
    """Test that create_rag_chat_prompt returns ChatPromptTemplate."""
    result = create_rag_chat_prompt()
    assert isinstance(result, ChatPromptTemplate)


def test_create_rag_chat_prompt_has_required_variables():
    """Test that RAG chat prompt has required input variables."""
    result = create_rag_chat_prompt()
    input_vars = result.input_variables
    assert "context" in input_vars
    assert "question" in input_vars


def test_create_rag_chat_prompt_idempotent():
    """Test that multiple calls create equivalent prompts."""
    result1 = create_rag_chat_prompt()
    result2 = create_rag_chat_prompt()
    assert result1.input_variables == result2.input_variables


def test_create_rag_chat_prompt_can_format():
    """Test that RAG chat prompt can be formatted."""
    prompt = create_rag_chat_prompt()
    result = prompt.format_messages(
        context="test context",
        question="test question",
        chat_history=[]
    )
    assert len(result) >= 2  # At least system and user message


def test_create_rag_chat_prompt_with_history():
    """Test RAG chat prompt with chat history."""
    prompt = create_rag_chat_prompt()
    history = [HumanMessage(content="Hi"), AIMessage(content="Hello")]
    result = prompt.format_messages(
        context="context",
        question="question",
        chat_history=history
    )
    assert len(result) >= 4  # system + history + user


# ============== Tests for create_cot_chat_prompt ==============

def test_create_cot_chat_prompt_returns_chat_prompt_template():
    """Test that create_cot_chat_prompt returns ChatPromptTemplate."""
    result = create_cot_chat_prompt()
    assert isinstance(result, ChatPromptTemplate)


def test_create_cot_chat_prompt_has_required_variables():
    """Test that CoT chat prompt has required input variables."""
    result = create_cot_chat_prompt()
    input_vars = result.input_variables
    assert "context" in input_vars
    assert "question" in input_vars


def test_create_cot_chat_prompt_can_format():
    """Test that CoT chat prompt can be formatted."""
    prompt = create_cot_chat_prompt()
    result = prompt.format_messages(
        context="test context",
        question="test question",
        chat_history=[]
    )
    assert len(result) >= 2


def test_create_cot_chat_prompt_different_from_rag():
    """Test that CoT chat prompt is different from RAG."""
    cot = create_cot_chat_prompt()
    rag = create_rag_chat_prompt()
    # They should have different system prompts
    assert cot != rag


# ============== Tests for build_rag_messages ==============

def test_build_rag_messages_returns_list():
    """Test that build_rag_messages returns a list."""
    result = build_rag_messages("context", "question")
    assert isinstance(result, list)


def test_build_rag_messages_returns_base_messages():
    """Test that build_rag_messages returns BaseMessage objects."""
    result = build_rag_messages("context", "question")
    assert all(isinstance(msg, BaseMessage) for msg in result)


def test_build_rag_messages_starts_with_system():
    """Test that build_rag_messages starts with system message."""
    result = build_rag_messages("context", "question")
    assert isinstance(result[0], SystemMessage)


def test_build_rag_messages_ends_with_human():
    """Test that build_rag_messages ends with human message."""
    result = build_rag_messages("context", "question")
    assert isinstance(result[-1], HumanMessage)


def test_build_rag_messages_without_history():
    """Test build_rag_messages without chat history."""
    result = build_rag_messages("context", "question")
    assert len(result) == 2  # System + Human


def test_build_rag_messages_with_history():
    """Test build_rag_messages with chat history."""
    history = [("Q1", "A1"), ("Q2", "A2")]
    result = build_rag_messages("context", "question", chat_history=history)
    assert len(result) == 6  # System + 4 history + Human


def test_build_rag_messages_with_none_history():
    """Test build_rag_messages with None history."""
    result = build_rag_messages("context", "question", chat_history=None)
    assert len(result) == 2


def test_build_rag_messages_with_empty_history():
    """Test build_rag_messages with empty history list."""
    result = build_rag_messages("context", "question", chat_history=[])
    assert len(result) == 2


def test_build_rag_messages_contains_context():
    """Test that build_rag_messages includes context in user message."""
    result = build_rag_messages("my special context", "question")
    user_message = result[-1]
    assert "my special context" in user_message.content


def test_build_rag_messages_contains_question():
    """Test that build_rag_messages includes question in user message."""
    result = build_rag_messages("context", "my special question")
    user_message = result[-1]
    assert "my special question" in user_message.content


def test_build_rag_messages_history_order():
    """Test that chat history is in correct order."""
    history = [("First", "Answer1"), ("Second", "Answer2")]
    result = build_rag_messages("context", "question", chat_history=history)
    # Index 0 is system, 1-4 is history, 5 is user
    assert result[1].content == "First"
    assert result[2].content == "Answer1"
    assert result[3].content == "Second"
    assert result[4].content == "Answer2"


# ============== Tests for build_cot_messages ==============

def test_build_cot_messages_returns_list():
    """Test that build_cot_messages returns a list."""
    result = build_cot_messages("context", "question")
    assert isinstance(result, list)


def test_build_cot_messages_returns_base_messages():
    """Test that build_cot_messages returns BaseMessage objects."""
    result = build_cot_messages("context", "question")
    assert all(isinstance(msg, BaseMessage) for msg in result)


def test_build_cot_messages_starts_with_system():
    """Test that build_cot_messages starts with system message."""
    result = build_cot_messages("context", "question")
    assert isinstance(result[0], SystemMessage)


def test_build_cot_messages_ends_with_human():
    """Test that build_cot_messages ends with human message."""
    result = build_cot_messages("context", "question")
    assert isinstance(result[-1], HumanMessage)


def test_build_cot_messages_without_history():
    """Test build_cot_messages without chat history."""
    result = build_cot_messages("context", "question")
    assert len(result) == 2


def test_build_cot_messages_with_history():
    """Test build_cot_messages with chat history."""
    history = [("Q1", "A1")]
    result = build_cot_messages("context", "question", chat_history=history)
    assert len(result) == 4  # System + 2 history + Human


def test_build_cot_messages_different_from_rag():
    """Test that CoT messages differ from RAG messages."""
    cot = build_cot_messages("context", "question")
    rag = build_rag_messages("context", "question")
    # System messages should be different
    assert cot[0].content != rag[0].content


def test_build_cot_messages_user_contains_step_by_step():
    """Test that CoT user message contains step-by-step."""
    result = build_cot_messages("context", "question")
    user_message = result[-1]
    assert "step" in user_message.content.lower()


def test_build_cot_messages_with_unicode():
    """Test build_cot_messages with unicode."""
    result = build_cot_messages("中文", "日本語")
    user_message = result[-1]
    assert "中文" in user_message.content
    assert "日本語" in user_message.content


def test_build_cot_messages_with_empty_inputs():
    """Test build_cot_messages with empty inputs."""
    result = build_cot_messages("", "")
    assert len(result) == 2
    assert isinstance(result[0], SystemMessage)
    assert isinstance(result[1], HumanMessage)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])