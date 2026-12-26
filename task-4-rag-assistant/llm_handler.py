"""Grounded Gemini answer generation for Task 4."""

from __future__ import annotations

from typing import Any, Optional

from google import genai
from google.genai import types

from config import (
    GEMINI_MODEL,
    INSUFFICIENT_INFO_MESSAGE,
    MAX_RELEVANCE_DISTANCE,
    validate_gemini_config,
)
from prompts import SYSTEM_INSTRUCTION, build_rag_user_prompt


def filter_relevant_chunks(
    retrieved_chunks: list[dict[str, Any]],
    max_distance: float = MAX_RELEVANCE_DISTANCE,
) -> list[dict[str, Any]]:
    """Pre-generation relevance gate: keep only chunks within the cosine distance threshold."""
    if not retrieved_chunks:
        return []
    return [
        chunk
        for chunk in retrieved_chunks
        if chunk.get("cosine_distance", 0.0) <= max_distance and str(chunk.get("text", "")).strip()
    ]


class RagLLMHandler:
    """Generates grounded answers from retrieved context using Google Gemini."""

    def __init__(
        self,
        client: Optional[Any] = None,
        model_id: str = GEMINI_MODEL,
        max_distance: float = MAX_RELEVANCE_DISTANCE,
    ) -> None:
        self._client = client
        self.model_id = model_id
        self.max_distance = max_distance

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key, model_id = validate_gemini_config()
        self.model_id = model_id
        self._client = genai.Client(api_key=api_key)
        return self._client

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Generate a grounded answer or return insufficient-information status."""
        relevant = filter_relevant_chunks(retrieved_chunks, max_distance=self.max_distance)
        if not relevant:
            return {
                "answer": INSUFFICIENT_INFO_MESSAGE,
                "status": "unsupported",
                "used_chunks": [],
                "sources": [],
                "model": self.model_id,
            }

        client = self._get_client()
        prompt = build_rag_user_prompt(question=question, retrieved_chunks=relevant)

        response = client.models.generate_content(
            model=self.model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.1,
            ),
        )
        answer_text = (response.text or "").strip()
        if not answer_text:
            answer_text = INSUFFICIENT_INFO_MESSAGE

        is_unsupported = INSUFFICIENT_INFO_MESSAGE.lower() in answer_text.lower()
        sources = sorted({str(c.get("filename", "unknown")) for c in relevant})

        if not is_unsupported:
            # Ensure source filenames are explicitly present in the final response
            missing_sources = [s for s in sources if s not in answer_text]
            if missing_sources and sources:
                answer_text = f"{answer_text}\n\nSources: {', '.join(sources)}"

        return {
            "answer": answer_text,
            "status": "unsupported" if is_unsupported else "answered",
            "used_chunks": relevant,
            "sources": [] if is_unsupported else sources,
            "model": self.model_id,
        }
