
This TODO list provides a step-by-step guide to implement the Personal Knowledge Base (PKB) Chatbot as specified in the Product Requirements Document (PRD) version 1.0. The process is divided into phases for clarity: **Preparation**, **Core Development**, **Integration and Enhancement**, **Testing and Evaluation**, **Security and Optimization**, and **Deployment**. Each step includes sub-tasks, estimated effort (low/medium/high), dependencies, and notes.

Assume a Python-based development environment. Use version control (e.g., Git) from the start. Total estimated time: 2-4 weeks for a solo developer, depending on experience.

## Phase 1: Preparation
### Step 1: Set Up Development Environment
- Install Python 3.12+.
- Create a virtual environment (e.g., `python -m venv venv`).
- Initialize a Git repository: `git init`.
- Create a `requirements.txt` file for dependencies.
- **Effort:** Low
- **Dependencies:** None
- **Notes:** Ensure hardware meets requirements (e.g., GPU for faster LLM inference if available).

### Step 2: Install Dependencies
- Add and install core libraries: `langchain`, `langchain-community`, `sentence-transformers`, `faiss-cpu`, `pypdf2`, `pdfplumber`, `streamlit`, `ollama`, `duckduckgo-search`, `nltk`, `pytest`, `bleach` (for sanitization).
- Run `pip install -r requirements.txt`.
- Download and set up Llama 3.1 via Ollama: `ollama pull llama3.1:8b` (or 70b if hardware allows).
- **Effort:** Low
- **Dependencies:** Step 1
- **Notes:** Use quantized models for CPU-only setups to reduce memory usage.

### Step 3: Review PRD and Gather Resources
- Re-read the PRD for functional/non-functional requirements.
- Collect sample documents (e.g., 5-10 PDFs/TXT files) for testing.
- Prepare a test dataset: Create a JSON file with 20-50 query-ground_truth pairs based on sample docs.
- **Effort:** Medium
- **Dependencies:** None
- **Notes:** Align with book concepts (e.g., from "AI Engineering" TOC: Use Chapters 5-6 for prompt engineering and RAG).

## Phase 2: Core Development
### Step 4: Implement Document Ingestion and Indexing
- Create `ingest.py`: Functions to load PDFs/TXT/MD using LangChain loaders (PyPDF2/pdfplumber).
- Implement chunking with `RecursiveCharacterTextSplitter` (chunk_size=800, overlap=100).
- Generate embeddings with `HuggingFaceEmbeddings("all-MiniLM-L6-v2")`.
- Build and save FAISS index: `FAISS.from_documents()`.
- Add incremental update logic (merge new docs into existing index).
- **Effort:** Medium
- **Dependencies:** Step 2
- **Notes:** Test with sample docs; ensure handling for large files.

### Step 5: Implement Retrieval (RAG)
- Create `retrieval.py`: Load FAISS index, embed queries, retrieve top-5 chunks (cosine similarity).
- Add optional re-ranking (e.g., simple BM25 using `rank_bm25` library if added).
- Integrate with LangChain's `RetrievalQA` chain.
- **Effort:** Medium
- **Dependencies:** Step 4
- **Notes:** Reference book Chapter 6 (RAG Architecture, Retrieval Algorithms).

### Step 6: Integrate LLM and Prompt Engineering
- Set up LLM: Use `Ollama(model="llama3.1")`.
- Create prompt templates in `prompts.py`: Include system/user prompts, few-shot examples (3-5), and chain-of-thought ("Think step-by-step").
- Build generation chain: Combine RAG retriever with prompt and LLM.
- Add conversation memory: `RunnableWithMessageHistory` (limit to 5-10 turns).
- **Effort:** High
- **Dependencies:** Steps 2, 5
- **Notes:** Draw from book Chapter 5 (Prompt Engineering Best Practices, Few-Shot, CoT).

## Phase 3: Integration and Enhancement
### Step 7: Implement Agent and Tools
- Create `agents.py`: Define tools (DuckDuckGoSearchRun, LLMMathChain).
- Set up `AgentExecutor` with ReAct agent type.
- Add query router: Use LLM zero-shot classification ("personal_doc" vs. "general") to decide RAG vs. agent.
- Integrate memory with agent.
- **Effort:** High
- **Dependencies:** Step 6
- **Notes:** Based on book Chapter 6 (Agents Overview, Tools, Planning).

### Step 8: Build User Interface
- Create `app.py` with Streamlit: Title, chat input, message history display.
- Add file uploader for documents.
- Display indexed docs list.
- Integrate ingestion, query processing, and response generation.
- Add feedback button (e.g., thumbs up/down to log for iteration).
- **Effort:** Medium
- **Dependencies:** Steps 4-7
- **Notes:** Keep UI simple; test responsiveness.

## Phase 4: Testing and Evaluation
### Step 9: Implement Evaluation Pipeline
- Create `eval.py`: Load test dataset JSON.
- Run queries through the system, compute metrics:
  - Accuracy: Semantic similarity or exact match.
  - Quality: BLEU/ROUGE using NLTK.
  - Latency: Timeit.
- Generate report (e.g., CSV or print summary).
- Set targets per PRD (e.g., accuracy ≥85%).
- **Effort:** Medium
- **Dependencies:** Steps 3, 8
- **Notes:** Align with book Chapter 4 (Evaluation Criteria, Methods).

### Step 10: Write Tests
- Use pytest: Create `tests/` directory.
- Unit tests: Ingestion, retrieval, prompts, tools.
- Integration tests: End-to-end query flow, agent routing.
- Edge case tests: Empty docs, malicious input, long queries, tool failures.
- Run tests: `pytest`.
- **Effort:** High
- **Dependencies:** Step 8
- **Notes:** Cover all PRD edge cases; aim for 80% coverage.

## Phase 5: Security and Optimization
### Step 11: Add Security Measures
- Sanitize inputs: Use `bleach` for chat inputs.
- Encrypt index/docs: Add optional `cryptography` lib for at-rest encryption.
- Limit tool scopes: No file system access in tools.
- Add logging: Query/response audit logs.
- Prompt safeguards: Instruct LLM to avoid harmful outputs.
- **Effort:** Medium
- **Dependencies:** Step 8
- **Notes:** Ensure no external data leaks; test for injections.

### Step 12: Optimize Performance
- Profile latency: Use cProfile or timeit on key functions.
- Tune: Adjust chunk size, k-value, model quantization.
- Handle large collections: Switch to IVFFlat index in FAISS if needed.
- **Effort:** Medium
- **Dependencies:** Steps 9-11
- **Notes:** Target <5s response; monitor memory.

## Phase 6: Deployment
### Step 13: Package and Deploy
- Create Dockerfile for containerization.
- Add README.md: Setup instructions, usage, troubleshooting.
- Test local run: `streamlit run app.py`.
- Optional: Deploy to private server (e.g., via Docker on VPS).
- **Effort:** Low
- **Dependencies:** All previous
- **Notes:** Version as v1.0; push to Git.

### Step 14: Iterate Based on Feedback
- Run full eval post-deployment.
- Collect user feedback.
- Prioritize fixes (e.g., improve prompts if accuracy low).
- Plan v1.1: Add out-of-scope features like OCR.
- **Effort:** Ongoing
- **Dependencies:** Step 13
- **Notes:** Use eval pipeline for continuous improvement.

## Completion Criteria
- All tests pass.
- Eval metrics meet PRD targets.
- App runs without crashes on sample data.
- Security audit: No vulnerabilities in basic scans.

Track progress in a tool like Trello or GitHub Issues. If stuck, reference "AI Engineering" book chapters for guidance.