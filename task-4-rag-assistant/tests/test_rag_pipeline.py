"""Unit and integration tests for Task 4 RAG pipeline (loading, chunking, ChromaDB, retrieval, grounding, logging)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TASK_DIR = Path(__file__).resolve().parent.parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from chunking import chunk_documents
from config import INSUFFICIENT_INFO_MESSAGE
from document_loader import load_documents
from llm_handler import RagLLMHandler
from main import append_jsonl_log, run_query
from retriever import retrieve_relevant_chunks
from vector_store import EmbeddingModelMismatchError, ingest_documents


class _FakeGeminiClient:
    def __init__(self, reply_text: str):
        self._reply_text = reply_text
        self.calls: list[dict] = []
        self.models = self

    def generate_content(self, model: str, contents: str, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(text=self._reply_text)


def test_document_loader_and_chunking_preserve_metadata():
    docs = load_documents()
    assert len(docs) == 4
    filenames = {d.metadata["filename"] for d in docs}
    assert filenames == {
        "maintenance_manual.txt",
        "machine_safety.txt",
        "troubleshooting.txt",
        "preventive_maintenance.txt",
    }

    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=50)
    assert len(chunks) > len(docs)
    for chunk in chunks:
        assert chunk.page_content.strip() != ""
        assert "filename" in chunk.metadata
        assert "source" in chunk.metadata
        assert "chunk_id" in chunk.metadata

    # Deterministic IDs across repeated chunking runs
    chunks_again = chunk_documents(docs, chunk_size=500, chunk_overlap=50)
    assert [c.metadata["chunk_id"] for c in chunks] == [
        c.metadata["chunk_id"] for c in chunks_again
    ]


def test_persistent_chromadb_ingestion_and_deduplication(tmp_path: Path):
    db_dir = tmp_path / "chroma_db"
    first = ingest_documents(persist_dir=db_dir, rebuild=True)
    assert first["status"] == "success"
    assert first["documents_loaded"] == 4
    assert first["newly_embedded_chunks"] == first["total_chunks"]
    assert first["collection_count"] == first["total_chunks"]

    # Re-ingest without changes: should avoid re-embedding unchanged chunks
    second = ingest_documents(persist_dir=db_dir, rebuild=False)
    assert second["newly_embedded_chunks"] == 0
    assert second["skipped_unchanged_chunks"] == second["total_chunks"]
    assert second["collection_count"] == first["collection_count"]


def test_embedding_model_mismatch_requires_rebuild(tmp_path: Path):
    db_dir = tmp_path / "chroma_db"
    ingest_documents(persist_dir=db_dir, rebuild=True)

    with pytest.raises(EmbeddingModelMismatchError, match="rebuild"):
        retrieve_relevant_chunks(
            query="How do I inspect a conveyor belt?",
            persist_dir=db_dir,
            embedding_model="sentence-transformers/paraphrase-MiniLM-L3-v2",
        )


@pytest.mark.parametrize(
    "question,expected_file",
    [
        ("How do I inspect a conveyor belt?", "maintenance_manual.txt"),
        ("What causes unusual vibration?", "troubleshooting.txt"),
        ("How should belt tension be checked?", "maintenance_manual.txt"),
        ("What should I do before performing repairs?", "machine_safety.txt"),
        ("What does the guide say about roller alignment?", "maintenance_manual.txt"),
        ("How often should components be inspected?", "preventive_maintenance.txt"),
        ("What does the knowledge base say about overheating?", "troubleshooting.txt"),
    ],
)
def test_retrieval_returns_expected_source_for_supported_questions(
    tmp_path: Path, question: str, expected_file: str
):
    db_dir = tmp_path / "chroma_db"
    ingest_documents(persist_dir=db_dir, rebuild=True)

    chunks = retrieve_relevant_chunks(query=question, top_k=3, persist_dir=db_dir)
    assert len(chunks) == 3
    retrieved_files = {c["filename"] for c in chunks}
    assert expected_file in retrieved_files
    for c in chunks:
        assert "chunk_id" in c
        assert "cosine_distance" in c
        assert "cosine_similarity" in c


def test_unsupported_question_returns_exact_insufficient_message(tmp_path: Path):
    db_dir = tmp_path / "chroma_db"
    ingest_documents(persist_dir=db_dir, rebuild=True)

    # Very unrelated question: either pre-generation distance gate triggers or Gemini returns exact message
    chunks = retrieve_relevant_chunks(
        query="Who invented the telephone?",
        top_k=3,
        persist_dir=db_dir,
    )
    fake_client = _FakeGeminiClient(INSUFFICIENT_INFO_MESSAGE)
    handler = RagLLMHandler(client=fake_client, max_distance=1.2)
    result = handler.generate_answer("Who invented the telephone?", chunks)
    assert result["answer"] == INSUFFICIENT_INFO_MESSAGE
    assert result["status"] == "unsupported"


def test_sensor_calibration_not_in_knowledge_base(tmp_path: Path):
    db_dir = tmp_path / "chroma_db"
    ingest_documents(persist_dir=db_dir, rebuild=True)

    chunks = retrieve_relevant_chunks(
        query="What is the recommended sensor-calibration procedure?",
        top_k=3,
        persist_dir=db_dir,
    )
    # None of the demo documents contain sensor calibration procedures
    assert all("sensor" not in c["text"].lower() or "calibration" not in c["text"].lower() for c in chunks)

    fake_client = _FakeGeminiClient(INSUFFICIENT_INFO_MESSAGE)
    handler = RagLLMHandler(client=fake_client)
    res = handler.generate_answer(
        "What is the recommended sensor-calibration procedure?", chunks
    )
    assert res["answer"] == INSUFFICIENT_INFO_MESSAGE
    assert res["status"] == "unsupported"


def test_grounded_answer_includes_sources_and_writes_jsonl_log(tmp_path: Path):
    db_dir = tmp_path / "chroma_db"
    log_file = tmp_path / "logs" / "rag_queries.jsonl"
    ingest_documents(persist_dir=db_dir, rebuild=True)

    chunks = retrieve_relevant_chunks(
        query="How do I inspect a conveyor belt?",
        top_k=3,
        persist_dir=db_dir,
    )
    fake_client = _FakeGeminiClient(
        "Perform a visual walkdown along both the carry and return sides and listen for unusual noises."
    )
    handler = RagLLMHandler(client=fake_client)
    gen = handler.generate_answer("How do I inspect a conveyor belt?", chunks)

    assert gen["status"] == "answered"
    assert "maintenance_manual.txt" in gen["answer"]

    append_jsonl_log(
        {
            "query": "How do I inspect a conveyor belt?",
            "generated_answer": gen["answer"],
            "status": gen["status"],
        },
        log_path=log_file,
    )
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["status"] == "answered"


def _has_real_gemini_key() -> bool:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key and key != "replace_with_your_key")


@pytest.mark.skipif(
    not _has_real_gemini_key(),
    reason="Real Gemini API key (GEMINI_API_KEY) is not configured.",
)
def test_real_gemini_rag_end_to_end(tmp_path: Path):
    ingest_documents(rebuild=False)
    log_file = tmp_path / "real_rag.jsonl"
    result = run_query("How do I inspect a conveyor belt?", log_path=log_file)
    assert result["status"] == "answered"
    assert "maintenance_manual.txt" in result["sources"]
