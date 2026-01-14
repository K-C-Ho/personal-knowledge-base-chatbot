"""
Agent and tool integration module.
Handles tool routing and execution (web search, calculator, etc.).
"""

from asteval import Interpreter
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun, Tool
from langchain_ollama import OllamaLLM
from langgraph.graph.state import CompiledStateGraph


def get_search_tool() -> Tool:
    """Create a DuckDuckGo search tool."""
    search = DuckDuckGoSearchRun()
    return Tool(
        name="Web Search",
        func=search.run,
        description="Useful for searching the web for current information.",
    )


@tool
def calculator(expression: str) -> str:
    """Execute mathematical calculations."""
    aeval = Interpreter()
    try:
        result = aeval(expression)
        if aeval.error:
            return f"Error: {aeval.error_msg}"
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def get_calculator_tool() -> Tool:
    """Create a calculator tool."""
    return Tool(
        name="Calculator",
        func=calculator.run,
        description="Useful for mathematical calculations.",
    )


def get_available_tools() -> list[Tool]:
    """Return all available tools for the agent."""
    tools = [
        get_search_tool(),
        get_calculator_tool(),
    ]
    return tools


def should_use_agent(query: str, llm: OllamaLLM) -> bool:
    """
    Decide whether to use agent (tools) or RAG for a query.
    Simple heuristic: check for keywords.
    """
    agent_keywords = ["calculate", "search", "web", "news", "current", "today"]
    query_lower = query.lower()
    return any(keyword in query_lower for keyword in agent_keywords)


def create_agent_runnable(llm: OllamaLLM) -> CompiledStateGraph:
    """Create and return an agent executor."""
    tools = get_available_tools()
    # Agent creation placeholder; implement based on LangChain version
    agent_runnable = create_agent(llm, tools)
    return agent_runnable
