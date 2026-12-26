"""Central configuration for Task 4 (Retrieval-Based AI Assistant - RAG)."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parent

load_dotenv(TASK_DIR / ".env")
load_dotenv(REPO_ROOT / ".env")

DOCUMENTS_DIR = TASK_DIR / "documents"
VECTOR_DB_DIR = TASK_DIR / "vector_db"
LOGS_DIR = TASK_DIR / "logs"
SAMPLE_OUTPUTS_DIR = TASK_DIR / "sample_outputs"
LOG_FILE_PATH = LOGS_DIR / "rag_queries.jsonl"

COLLECTION_NAME = "maintenance_documents"

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
HF_EMBEDDING_MODEL = (
    os.getenv("HF_EMBEDDING_MODEL", DEFAULT_HF_EMBEDDING_MODEL).strip()
    or DEFAULT_HF_EMBEDDING_MODEL
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "3"))

# Cosine distance threshold (Chroma cosine distance is in [0, 2]; lower is more similar).
# Chunks with distance above this threshold are treated as non-relevant evidence.
MAX_RELEVANCE_DISTANCE = float(os.getenv("MAX_RELEVANCE_DISTANCE", "1.35"))

INSUFFICIENT_INFO_MESSAGE = (
    "Sufficient information is not available in the maintenance knowledge base."
)


def validate_gemini_config() -> tuple[str, str]:
    """Validate and return (api_key, model_id) for Gemini generation."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_id = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    if not api_key or api_key == "replace_with_your_key":
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set a valid GEMINI_API_KEY in .env or environment variables."
        )
    return api_key, model_id
