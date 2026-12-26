"""Persistent ChromaDB vector store management for Task 4."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import chromadb
from langchain_core.documents import Document

from chunking import chunk_documents
from config import COLLECTION_NAME, HF_EMBEDDING_MODEL, VECTOR_DB_DIR
from document_loader import load_documents
from embeddings import EmbeddingService, get_embedding_service

logger = logging.getLogger(__name__)


class EmbeddingModelMismatchError(RuntimeError):
    """Raised when the persisted ChromaDB collection was built with a different embedding model."""


def get_chroma_client(persist_dir: Path = VECTOR_DB_DIR) -> chromadb.PersistentClient:
    """Create or open a persistent ChromaDB client."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def _validate_collection_model(collection: Any, expected_model: str) -> None:
    metadata = collection.metadata or {}
    stored_model = metadata.get("embedding_model")
    if stored_model and stored_model != expected_model:
        raise EmbeddingModelMismatchError(
            f"ChromaDB collection '{collection.name}' was indexed with embedding model "
            f"'{stored_model}', but current HF_EMBEDDING_MODEL is '{expected_model}'. "
            "Run ingestion with --rebuild to re-embed all documents."
        )


def get_existing_collection(
    persist_dir: Path = VECTOR_DB_DIR,
    collection_name: str = COLLECTION_NAME,
    expected_model: str = HF_EMBEDDING_MODEL,
):
    """Open an existing ChromaDB collection and validate its embedding model metadata."""
    client = get_chroma_client(persist_dir)
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise FileNotFoundError(
            f"ChromaDB collection '{collection_name}' not found in {persist_dir}. "
            "Run ingestion first: python main.py ingest"
        ) from exc
    _validate_collection_model(collection, expected_model)
    return collection


def ingest_documents(
    documents_dir: Optional[Path] = None,
    persist_dir: Path = VECTOR_DB_DIR,
    collection_name: str = COLLECTION_NAME,
    embedding_model: str = HF_EMBEDDING_MODEL,
    rebuild: bool = False,
    embedding_service: Optional[EmbeddingService] = None,
) -> dict[str, Any]:
    """Load, chunk, embed, and persistently store maintenance documents in ChromaDB."""
    docs = load_documents() if documents_dir is None else load_documents(documents_dir)
    chunks: list[Document] = chunk_documents(docs)

    client = get_chroma_client(persist_dir)

    if rebuild:
        try:
            client.delete_collection(name=collection_name)
            logger.info("Deleted existing collection '%s' for rebuild.", collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": embedding_model,
        },
    )
    _validate_collection_model(collection, embedding_model)

    existing_ids = set(collection.get(include=[])["ids"])
    current_ids = {chunk.metadata["chunk_id"] for chunk in chunks}

    # Remove stale chunks if source documents changed
    stale_ids = list(existing_ids - current_ids)
    if stale_ids:
        collection.delete(ids=stale_ids)

    new_chunks = [c for c in chunks if c.metadata["chunk_id"] not in existing_ids]
    if new_chunks:
        svc = embedding_service or get_embedding_service(embedding_model)
        texts = [c.page_content for c in new_chunks]
        vectors = svc.embed_documents(texts)
        ids = [c.metadata["chunk_id"] for c in new_chunks]
        metadatas = [
            {
                "filename": str(c.metadata["filename"]),
                "source": str(c.metadata["source"]),
                "chunk_index": int(c.metadata["chunk_index"]),
                "chunk_id": str(c.metadata["chunk_id"]),
                "embedding_model": embedding_model,
            }
            for c in new_chunks
        ]
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )

    return {
        "status": "success",
        "collection_name": collection_name,
        "embedding_model": embedding_model,
        "rebuilt": rebuild,
        "documents_loaded": len(docs),
        "total_chunks": len(chunks),
        "newly_embedded_chunks": len(new_chunks),
        "skipped_unchanged_chunks": len(chunks) - len(new_chunks),
        "removed_stale_chunks": len(stale_ids),
        "collection_count": collection.count(),
    }
