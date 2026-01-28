# Personal Knowledge Base Chatbot

A private, locally-run conversational AI assistant for querying your personal documents using Retrieval-Augmented Generation (RAG) with open-source LLMs.

## Features

- **Local Privacy**: All processing runs locally; no data sent to external services.
- **RAG-Powered**: Retrieves relevant document context for accurate, grounded answers.
- **Open-Source LLM**: Uses Llama 3.1 (or compatible) via Ollama.
- **Document Support**: Indexes PDF, TXT, and Markdown files.
- **Simple UI**: Web-based chat interface built with Streamlit.
- **Extensible**: Agent framework for web search and calculation tools.

## Setup

### Prerequisites

- Python 3.12+
- Ollama installed and running ([ollama.ai](https://ollama.ai))

### Installation

1. **Clone the repository**:
   ```bash
   git clone 
   cd personal-knowledge-base-chatbot
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the LLM**:
   ```bash
   ollama pull llama3.1:8b
   ```

5. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env if needed (optional; defaults are provided)
   ```

### Running the Application

Start the Streamlit app:
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Usage

1. **Upload Documents**: Use the sidebar to upload PDF, TXT, or Markdown files.
2. **Index**: Click "Index Documents" to process and embed your files.
3. **Chat**: Ask questions about your documents in the chat box.
4. **Feedback**: Rate responses to help improve the system.

## Project Structure

```
.
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env.example          # Example environment configuration
├── README.md             # This file
├── src/
│   ├── __init__.py
│   ├── ingest.py         # Document loading, chunking, embedding
│   ├── retrieval.py      # FAISS index queries and context retrieval
│   ├── prompts.py        # Prompt templates and engineering
│   ├── agents.py         # Tool integration and agent routing
│   └── session.py        # Session and chat history management
├── tests/
│   ├── __init__.py
│   ├── test_ingest.py    # Tests for document ingestion
│   ├── test_retrieval.py # Tests for retrieval module
│   ├── test_prompts.py   # Tests for prompt utilities
│   └── test_session.py   # Tests for session management
└── data/
    ├── documents/        # Input documents (user-provided)
    ├── faiss_index/      # FAISS vector index (auto-created)
    └── samples/          # Sample documents for testing
```

## Running Tests

```bash
pytest tests/
```

## Configuration

Edit `.env` to customize:

- `ENVIRONMENT`: `dev`, `test`, or `prod`
- `OLLAMA_MODEL`: LLM model name (default: `llama3.1:8b`)
- `CHUNK_SIZE`: Document chunk size in tokens (default: 800)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 100)
- `RETRIEVAL_K`: Number of context chunks to retrieve (default: 5)
- `MAX_HISTORY_LENGTH`: Maximum number of chat history (default: 20)
- `FAISS_INDEX_PATH`: Local path to save FAISS index (default: `./data/faiss_index`)
- `DOCUMENTS_PATH`: Local path to save uploaded documents (default: `./data/documents`)

## Architecture

### Document Ingestion
1. Load documents from disk (PDF, TXT, MD).
2. Split into overlapping chunks using `RecursiveCharacterTextSplitter`.
3. Generate embeddings using `all-MiniLM-L6-v2`.
4. Store in FAISS for fast similarity search.

### Query Processing (RAG)
1. Embed the user query.
2. Retrieve top-K similar document chunks from FAISS.
3. Format prompt with context and query.
4. Send to Ollama LLM for generation.
5. Return response to user.

### Tools
- **Web Search**: DuckDuckGo (no API key required).
- **Calculator**: Mathematical calculations using asteval.

## Troubleshooting

### Ollama Not Running
Ensure Ollama is started:
```bash
ollama serve
```

### Out of Memory
- Use a smaller model: `ollama pull llama3.2:3b` or `ollama pull mistral`
- Reduce `CHUNK_SIZE` in `.env`.
- Use CPU-optimized quantization: `ollama pull llama3.1:8b-q4_0`

### Index Not Found
Run document ingestion first via the Streamlit UI or:
```bash
python -c "from src.ingest import ingest_documents; ingest_documents(['path/to/doc.pdf'])"
```

## Future Enhancements

- OCR support for scanned PDFs
- Hybrid search (semantic + keyword)
- Document summarization
- Voice input/output
- API endpoint for external tools

## License



## Support

For issues or questions, please open a GitHub issue or contact the maintainer.
