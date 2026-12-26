"""Central configuration for Task 2 (MCP Server + Tool Integration)."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parent

# Load task-local .env first if present, then fall back to repository root .env
load_dotenv(TASK_DIR / ".env")
load_dotenv(REPO_ROOT / ".env")

DB_PATH = TASK_DIR / "database" / "maintenance.db"
SAMPLE_FILES_DIR = TASK_DIR / "sample_files"
SERVER_SCRIPT = TASK_DIR / "server.py"
SAMPLE_OUTPUTS_DIR = TASK_DIR / "sample_outputs"

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "5"))


def validate_gemini_config() -> tuple[str, str]:
    """Validate and return (api_key, model_id) for Gemini calls."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_id = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    if not api_key or api_key == "replace_with_your_key":
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set a valid GEMINI_API_KEY in .env or environment variables."
        )
    return api_key, model_id
