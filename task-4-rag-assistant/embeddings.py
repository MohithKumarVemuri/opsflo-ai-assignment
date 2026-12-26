"""Local Hugging Face Sentence Transformers embedding service for Task 4."""

from __future__ import annotations

import logging
from typing import Optional

from config import HF_EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class EmbeddingInitializationError(RuntimeError):
    """Raised when the local SentenceTransformer model cannot be loaded."""


class EmbeddingService:
    """Loads a SentenceTransformer model once and reuses it for documents and queries."""

    def __init__(self, model_name: str = HF_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading local Hugging Face embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            return self._model
        except Exception as exc:
            raise EmbeddingInitializationError(
                f"Failed to load SentenceTransformer model '{self.model_name}': {exc}"
            ) from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks with L2-normalized vectors."""
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user query with the exact same model and normalization."""
        if not query or not query.strip():
            raise ValueError("Query text must be non-empty.")
        model = self._load_model()
        vector = model.encode(
            query.strip(),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vector.tolist()


_cached_services: dict[str, EmbeddingService] = {}


def get_embedding_service(model_name: Optional[str] = None) -> EmbeddingService:
    """Return a cached EmbeddingService instance for the given model name."""
    target_model = (model_name or HF_EMBEDDING_MODEL).strip()
    if target_model not in _cached_services:
        _cached_services[target_model] = EmbeddingService(target_model)
    return _cached_services[target_model]
