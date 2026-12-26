"""Restricted UTF-8 file-reading tool scoped to sample_files/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config import SAMPLE_FILES_DIR


def read_maintenance_file(
    filename: str,
    base_dir: Path = SAMPLE_FILES_DIR,
) -> dict[str, Any]:
    """Read a UTF-8 text file from the approved sample_files directory."""
    if not isinstance(filename, str) or not filename.strip():
        return {
            "status": "error",
            "error": "Filename must be a non-empty string.",
            "filename": str(filename),
            "content": None,
        }

    cleaned = filename.strip()
    requested = Path(cleaned)

    # Reject absolute paths, drive letters, and explicit traversal segments
    if requested.is_absolute() or ".." in requested.parts or "\\" in cleaned or "/" in cleaned:
        return {
            "status": "error",
            "error": "Path traversal, directory separators, and absolute paths are not permitted.",
            "filename": cleaned,
            "content": None,
        }

    approved_root = base_dir.resolve()
    candidate = approved_root / cleaned

    # Reject symlinks that escape the approved directory
    try:
        resolved_candidate = candidate.resolve(strict=False)
        if not resolved_candidate.is_relative_to(approved_root):
            return {
                "status": "error",
                "error": "Access denied: resolved path escapes the approved sample_files directory.",
                "filename": cleaned,
                "content": None,
            }
    except OSError as exc:
        return {
            "status": "error",
            "error": f"Failed to resolve path: {exc}",
            "filename": cleaned,
            "content": None,
        }

    if not resolved_candidate.exists():
        return {
            "status": "error",
            "error": f"File '{cleaned}' does not exist in sample_files/.",
            "filename": cleaned,
            "content": None,
        }

    if not resolved_candidate.is_file():
        return {
            "status": "error",
            "error": f"'{cleaned}' is not a regular file.",
            "filename": cleaned,
            "content": None,
        }

    try:
        content = resolved_candidate.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {
            "status": "error",
            "error": f"Unable to read file '{cleaned}' as UTF-8 text: {exc}",
            "filename": cleaned,
            "content": None,
        }

    if not content.strip():
        return {
            "status": "error",
            "error": f"File '{cleaned}' is empty.",
            "filename": cleaned,
            "content": "",
        }

    return {
        "status": "success",
        "filename": resolved_candidate.name,
        "char_count": len(content),
        "content": content,
    }
