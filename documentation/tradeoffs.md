# Engineering Tradeoffs

## 1. SQLite (Read-Only) vs. External RDBMS (Task 2)
- **Choice:** Local SQLite opened with `?mode=ro` URI mode and parameterized structured filters.
- **Tradeoff:** Zero external database setup and deterministic testability, at the expense of single-node concurrency and no multi-user role-based access control.
- **Safety:** Exposing structured filter parameters (`priority`, `status`, `equipment_name`, `category`, `limit`) instead of arbitrary model-generated SQL eliminates SQL injection surface area while still demonstrating strict read-only validation.

## 2. Local Hugging Face `all-MiniLM-L6-v2` vs. Hosted Embeddings (Task 4)
- **Choice:** `sentence-transformers/all-MiniLM-L6-v2` running locally on CPU/GPU.
- **Tradeoff:** Zero API cost, no Hugging Face API token required, and strict provider separation from Gemini; trades off slightly lower semantic nuance on long or domain-specialized texts compared to larger hosted embedding models.

## 3. Persistent ChromaDB vs. In-Memory FAISS or Managed Vector DB (Task 4)
- **Choice:** Local `chromadb.PersistentClient` under `vector_db/`.
- **Tradeoff:** Survives process restarts without re-embedding unchanged chunks and stores metadata + vectors together, while avoiding external cloud infrastructure. Not suitable for high-throughput distributed writes without moving to Chroma server mode or a managed vector store.

## 4. LangChain Components vs. Custom Splitters (Task 4)
- **Choice:** `langchain-core` `Document` and `langchain-text-splitters` `RecursiveCharacterTextSplitter` for document representation and chunking, paired with direct `chromadb` and `google-genai` SDK calls.
- **Tradeoff:** Keeps chunking clean and standard without hiding retrieval distance metrics, embedding-model mismatch checks, or Gemini prompt/grounding logic behind opaque chain abstractions.

## 5. CLI Entrypoints vs. Web UI
- **Choice:** Clean Python CLIs (`client.py` and `main.py`) with structured JSON/text output and JSONL logging.
- **Tradeoff:** Prioritizes reproducibility, automated testing, and protocol clarity over frontend polish.
