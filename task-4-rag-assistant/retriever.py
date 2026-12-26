"""Similarity retrieval against the persistent ChromaDB collection for Task 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from config import COLLECTION_NAME, HF_EMBEDDING_MODEL, TOP_K, VECTOR_DB_DIR
from embeddings import EmbeddingService, get_embedding_service
from vector_store import get_existing_collection


def retrieve_relevant_chunks(
    query: str,
    top_k: int = TOP_K,
    persist_dir: Path = VECTOR_DB_DIR,
    collection_name: str = COLLECTION_NAME,
    embedding_model: str = HF_EMBEDDING_MODEL,
    embedding_service: Optional[EmbeddingService] = None,
) -> list[dict[str, Any]]:
    """Embed a query and retrieve the top-k matching chunks from ChromaDB."""
    if not query or not query.strip():
        return []
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    collection = get_existing_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
        expected_model=embedding_model,
    )
    total_count = collection.count()
    if total_count == 0:
        return []

    svc = embedding_service or get_embedding_service(embedding_model)
    query_vector = svc.embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, total_count),
        include=["documents", "metadatas", "distances"],
    )

    ids_list = (results.get("ids") or [[]])[0]
    docs_list = (results.get("documents") or [[]])[0]
    metas_list = (results.get("metadatas") or [[]])[0]
    dists_list = (results.get("distances") or [[]])[0]

    retrieved: list[dict[str, Any]] = []
    for chunk_id, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
        distance = float(dist)
        # ChromaDB with hnsw:space="cosine" returns cosine distance = 1 - cosine_similarity
        cosine_similarity = round(1.0 - distance, 4)
        retrieved.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "filename": (meta or {}).get("filename", "unknown"),
                "source": (meta or {}).get("source", "unknown"),
                "cosine_distance": round(distance, 4),
                "cosine_similarity": cosine_similarity,
            }
        )

    return retrieved
