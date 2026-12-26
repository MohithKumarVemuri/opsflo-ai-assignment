# Task 4 — Retrieval-Based AI Assistant (RAG)

An independent Python RAG application for industrial maintenance documentation using **LangChain** document/text-splitting components, local **Hugging Face Sentence Transformers** (`sentence-transformers/all-MiniLM-L6-v2`) embeddings, persistent **ChromaDB** storage, and **Google Gemini** (`google-genai`) grounded answer generation.

## Pipeline Overview

1. **Documents (`documents/`)**: Four demonstration maintenance documents (`maintenance_manual.txt`, `machine_safety.txt`, `troubleshooting.txt`, `preventive_maintenance.txt`), clearly labeled as non-manufacturer demonstration texts.
2. **Document Loading (`document_loader.py`)**: Loads `.txt`/`.md` files from `documents/` into LangChain `Document` objects while preserving `filename` and relative `source` metadata and skipping empty or unreadable files.
3. **Chunking (`chunking.py`)**: Uses `RecursiveCharacterTextSplitter` with `chunk_size=500` and `chunk_overlap=50`, generating deterministic `chunk_id`s from source path, index, and content.
4. **Local Embeddings (`embeddings.py`)**: Loads `HF_EMBEDDING_MODEL` (`sentence-transformers/all-MiniLM-L6-v2`) once locally with L2-normalized embeddings for both documents and queries (no Hugging Face API token required).
5. **Persistent Vector Store (`vector_store.py`)**: Stores chunks, vectors, and metadata in ChromaDB under `vector_db/` (collection `maintenance_documents`, cosine distance). Re-ingestion skips unchanged chunks via deterministic IDs, and embedding-model mismatches raise an error requiring `--rebuild`.
6. **Retrieval (`retriever.py`)**: Embeds the user question with the same model and retrieves top `k=3` chunks with `cosine_distance` and `cosine_similarity = 1 - cosine_distance`.
7. **Grounded Generation & Logging (`llm_handler.py`, `prompts.py`, `main.py`)**:
   - Pre-generation relevance check rejects queries with no retrieved chunks within `MAX_RELEVANCE_DISTANCE` (`1.35`).
   - Gemini is instructed to answer **only** from retrieved context (treated as untrusted data) and return `Sufficient information is not available in the maintenance knowledge base.` when evidence is lacking.
   - Every query appends a structured JSONL record (without secrets) to `logs/rag_queries.jsonl`.

## Local Setup & Commands

From `task-4-rag-assistant/`:

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Ingest documents into persistent ChromaDB
python main.py ingest --rebuild

# 3. Test retrieval independently (no Gemini API key required)
python main.py retrieve "How do I inspect a conveyor belt?"

# 4. Ask a grounded question (requires GEMINI_API_KEY in .env)
python main.py query "How do I inspect a conveyor belt?"
python main.py query "Who invented the telephone?"

# 5. Run automated tests
pytest -v
```

## Sample Outputs

See [sample_outputs/](sample_outputs/) for captured ingestion, retrieval, grounded query, and unsupported-question outputs.
