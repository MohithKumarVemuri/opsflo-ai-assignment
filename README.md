# OpsFlo AI Developer Intern Assignment

Two independent, runnable Python applications built in a single repository:
- **Task 2 (`task-2-mcp-tool-integration/`)**: Model Context Protocol (MCP) server and client over `stdio` exposing read-only SQLite, restricted file-reading, and deterministic calculator tools to Google Gemini.
- **Task 4 (`task-4-rag-assistant/`)**: Retrieval-Based AI Assistant (RAG) using local Hugging Face Sentence Transformers embeddings, persistent ChromaDB storage, LangChain document splitting, and Google Gemini grounded generation.

## Why Task 2 and Task 4 Are Separate

Task 2 evaluates **protocol-based tool integration** (live MCP tool discovery, schema translation, and bounded function calling), whereas Task 4 evaluates **retrieval-augmented generation** (offline chunking, local embeddings, persistent vector indexing, similarity retrieval, and strict context grounding). Keeping them in separate, independently runnable directories preserves clean boundaries, separate dependency sets, and clear interview walkthroughs.

## Technology Stack

| Layer | Choice |
| --- | --- |
| Language | Python 3.10+ (verified on Python 3.11.9) |
| LLM | Google Gemini via `google-genai` (`GEMINI_MODEL=gemini-2.5-flash`) |
| MCP Server/Client | Official Python `mcp` SDK (`MCPServer` / `ClientSession`, `stdio` transport) |
| RAG Splitting | `langchain-core` & `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) |
| Local Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `sentence-transformers` |
| Vector Database | ChromaDB (`chromadb.PersistentClient`) |
| Task 2 Database | SQLite (read-only URI mode `?mode=ro`) |
| Validation | Pydantic |
| Testing | pytest |
| Configuration | `python-dotenv` |
| Logging | Python `logging` + append-only JSONL (`logs/rag_queries.jsonl`) |

## Repository Structure

```text
opsflo-ai-assignment/
├── task-2-mcp-tool-integration/
│   ├── server.py
│   ├── client.py
│   ├── llm_handler.py
│   ├── config.py
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── sql_tool.py
│   │   ├── file_tool.py
│   │   └── calculator_tool.py
│   ├── database/
│   │   └── seed_database.py
│   ├── sample_files/
│   │   └── maintenance.txt
│   ├── sample_outputs/
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
├── task-4-rag-assistant/
│   ├── main.py
│   ├── config.py
│   ├── document_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm_handler.py
│   ├── prompts.py
│   ├── documents/
│   │   ├── maintenance_manual.txt
│   │   ├── machine_safety.txt
│   │   ├── troubleshooting.txt
│   │   └── preventive_maintenance.txt
│   ├── vector_db/
│   ├── logs/
│   ├── sample_outputs/
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
├── documentation/
│   ├── architecture.md
│   ├── assumptions.md
│   ├── tradeoffs.md
│   └── production_improvements.md
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Prerequisites

- **Python 3.10+** (tested with Python 3.11.9)
- **pip**
- A **Google Gemini API key** (for live LLM generation and tool-calling queries; all non-LLM components and mocked tests run without a key)

## Installation

From the repository root (`opsflo-ai-assignment/`):

```powershell
# Optional: create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies for both tasks (or install per-task requirements.txt)
pip install -r requirements.txt
```

## Environment Configuration

Copy `.env.example` to `.env` at the repository root and set your `GEMINI_API_KEY`:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Never commit `.env`.

## Running Task 2 (MCP Server + Tool Integration)

```powershell
cd task-2-mcp-tool-integration

# 1. Seed the SQLite database
python database/seed_database.py

# 2. Discover live MCP tools over stdio (works without GEMINI_API_KEY)
python client.py discover

# 3. Run an end-to-end Gemini + MCP query (requires GEMINI_API_KEY)
python client.py ask "Calculate downtime cost for 5 hours at 2000 INR per hour."
python client.py ask "Show all maintenance records with high priority."
```

## Running Task 4 (RAG Assistant)

```powershell
cd task-4-rag-assistant

# 1. Ingest and embed documents into persistent ChromaDB
python main.py ingest --rebuild

# 2. Test retrieval independently (works without GEMINI_API_KEY)
python main.py retrieve "How do I inspect a conveyor belt?"

# 3. Query the RAG assistant with Gemini grounding (requires GEMINI_API_KEY)
python main.py query "How do I inspect a conveyor belt?"
python main.py query "Who invented the telephone?"
```

## Running Tests

```powershell
# Task 2 tests
cd task-2-mcp-tool-integration
pytest -v

# Task 4 tests
cd ..\task-4-rag-assistant
pytest -v
```

Note: Real Gemini integration tests automatically skip when `GEMINI_API_KEY` is not configured or remains the placeholder value.

## Sample Outputs

- Task 2 sample outputs: [task-2-mcp-tool-integration/sample_outputs/](task-2-mcp-tool-integration/sample_outputs/)
- Task 4 sample outputs: [task-4-rag-assistant/sample_outputs/](task-4-rag-assistant/sample_outputs/)

## Architecture Overview

See [documentation/architecture.md](documentation/architecture.md) for Mermaid diagrams of both Task 2 and Task 4, plus:
- [documentation/assumptions.md](documentation/assumptions.md)
- [documentation/tradeoffs.md](documentation/tradeoffs.md)
- [documentation/production_improvements.md](documentation/production_improvements.md)

## Assumptions and Limitations

- **Demo Knowledge Base**: Task 4 documents are demonstration references only, not manufacturer-approved procedures.
- **API Key Dependency**: Without `GEMINI_API_KEY`, local MCP discovery, SQLite/file/calculator tools, Hugging Face embeddings, ChromaDB ingestion/retrieval, and mocked tests all run locally, while live Gemini responses cannot be executed.
- **Single-Node Local Scope**: Both applications use local stdio / local ChromaDB persistence; see [documentation/production_improvements.md](documentation/production_improvements.md) for multi-user scaling.
