"""Document chunking using LangChain's RecursiveCharacterTextSplitter.

Initial settings rationale:
- chunk_size = 500: Keeps each chunk focused on a single maintenance procedure or
  bulleted subsection (~80-110 words), fitting comfortably within
  sentence-transformers/all-MiniLM-L6-v2's 256-token sequence limit without truncation.
- chunk_overlap = 50: Preserves ~10% context continuity across adjacent chunks so
  multi-step instructions or section headings are not abruptly severed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE


def generate_chunk_id(source: str, chunk_index: int, content: str) -> str:
    """Generate a deterministic, stable chunk ID from source path, index, and content."""
    stem = Path(source).stem
    digest = hashlib.sha256(f"{source}\n{chunk_index}\n{content}".encode("utf-8")).hexdigest()[:12]
    return f"{stem}_{chunk_index}_{digest}"


def chunk_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into non-empty chunks while preserving metadata and deterministic IDs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []
    for doc in documents:
        if not doc.page_content or not doc.page_content.strip():
            continue

        split_docs = splitter.split_documents([doc])
        source = str(doc.metadata.get("source") or doc.metadata.get("filename") or "unknown")
        filename = str(doc.metadata.get("filename") or Path(source).name)

        chunk_idx = 0
        for chunk in split_docs:
            cleaned = chunk.page_content.strip()
            if not cleaned:
                continue

            chunk_id = generate_chunk_id(source=source, chunk_index=chunk_idx, content=cleaned)
            metadata = dict(doc.metadata)
            metadata.update(
                {
                    "filename": filename,
                    "source": source,
                    "chunk_index": chunk_idx,
                    "chunk_id": chunk_id,
                }
            )
            all_chunks.append(Document(page_content=cleaned, metadata=metadata))
            chunk_idx += 1

    return all_chunks
