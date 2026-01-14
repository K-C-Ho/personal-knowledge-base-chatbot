"""
Main Streamlit application for the Personal Knowledge Base Chatbot.
"""

import os
from dotenv import load_dotenv
from langchain_core.runnables import RunnableParallel
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile
from src.retrieval import build_cot_chain_with_history

# Load environment variables
load_dotenv()


def initialize_session_state():
    """Initialize session state for conversation history."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "cot_chain" not in st.session_state or "session_id" not in st.session_state:
        st.session_state.cot_chain, st.session_state.session_id = build_cot_chain_with_history()


def process_query(question: str, cot_chain: RunnableParallel = None, session_id: str = None) -> str:
    """Process user query and generate response using CoT chain."""
    if cot_chain is None:
        return "CoT chain not initialized. Please upload documents first."
    if session_id is None:
        return "Session ID not found. Please upload documents again."
    try:
        response = cot_chain.invoke({"question": question}, config={"configurable": {"session_id": session_id}})
        return response
    except Exception as e:
        return f"Error generating response: {e}"


def save_uploaded_files(uploaded_files: list[UploadedFile], directory: str) -> list[str]:
    """Save uploaded files to the specified directory and return their paths."""
    for uploaded_file in uploaded_files:
        file_path = os.path.join(directory, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        print(f"Uploaded file saved to: {file_path}")


def main():
    """Main Streamlit app."""
    st.set_page_config(page_title="PKB Chatbot", layout="wide")
    st.title("🤖 Personal Knowledge Base Chatbot")

    initialize_session_state()

    # Sidebar: Document management
    with st.sidebar:
        st.header("📁 Document Management")
        uploaded_files = st.file_uploader(
            "Upload documents (PDF, TXT, MD)",
            accept_multiple_files=True,
            type=["pdf", "txt", "md"],
        )

        if uploaded_files:
            if st.session_state.cot_chain is not None:
                action = st.radio(
                    "What would you like to do?",
                    ["Add to existing index", "Create new index"],
                    key="index_action"
                )
            else:
                action = "Create new index"
                st.info("No existing index found. A new one will be created.")

            if st.button("Index Documents"):
                with st.spinner("Indexing documents..."):
                    # Save uploaded files to disk
                    documents_path = os.getenv("DOCUMENTS_PATH", "./data/documents")
                    os.makedirs(documents_path, exist_ok=True)
                    save_uploaded_files(uploaded_files, documents_path)

                    # Ingest or update based on user choice
                    if action == "Add to existing index":
                        st.session_state.cot_chain, _ = build_cot_chain_with_history(session_id=st.session_state.session_id)
                    else:
                        st.session_state.cot_chain, st.session_state.session_id = build_cot_chain_with_history()
                    st.success("Documents indexed successfully!")

        st.header("ℹ️ Info")
        if st.session_state.cot_chain is not None and st.session_state.session_id is not None:
            st.info("✓ CoT chain initialized and ready.")
        else:
            st.warning("⚠️ CoT chain not initialized yet.")

    # Main chat interface
    st.subheader("Chat")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if user_input := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate response
        with st.spinner("Generating response..."):
            response = process_query(user_input, st.session_state.cot_chain, st.session_state.session_id)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })
        with st.chat_message("assistant"):
            st.markdown(response)

        # Feedback (placeholder)
        col1, col2 = st.columns(2)
        with col1:
            st.button("👍 Helpful")
        with col2:
            st.button("👎 Not Helpful")


if __name__ == "__main__":
    main()
