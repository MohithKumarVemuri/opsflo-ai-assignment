"""Document loader for Task 4 maintenance knowledge-base files."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document

from config import DOCUMENTS_DIR, TASK_DIR

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md"}


def load_documents(documents_dir: Path = DOCUMENTS_DIR) -> list[Document]:
    """Load supported UTF-8 text/markdown documents from documents_dir into LangChain Documents."""
    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory does not exist: {documents_dir}")
    if not documents_dir.is_dir():
        raise NotADirectoryError(f"Documents path is not a directory: {documents_dir}")

    loaded_docs: list[Document] = []
    for path in sorted(documents_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.debug("Skipping unsupported file: %s", path.name)
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping unreadable document %s: %s", path.name, exc)
            continue

        if not text.strip():
            logger.warning("Skipping empty document: %s", path.name)
            continue

        try:
            rel_path = path.resolve().relative_to(TASK_DIR.resolve()).as_posix()
        except ValueError:
            rel_path = path.name

        loaded_docs.append(
            Document(
                page_content=text,
                metadata={
                    "filename": path.name,
                    "source": rel_path,
                },
            )
        )

    return loaded_docs
