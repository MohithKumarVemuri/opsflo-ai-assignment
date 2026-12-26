"""CLI entry point for Task 4: Retrieval-Based AI Assistant (RAG)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config import (
    GEMINI_MODEL,
    HF_EMBEDDING_MODEL,
    LOG_FILE_PATH,
    TOP_K,
)
from llm_handler import RagLLMHandler
from retriever import retrieve_relevant_chunks
from vector_store import EmbeddingModelMismatchError, ingest_documents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("task4.rag")


def append_jsonl_log(record: dict[str, Any], log_path: Path = LOG_FILE_PATH) -> None:
    """Append a structured query log entry as one JSON line without secrets."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_query(
    question: str,
    top_k: int = TOP_K,
    llm_handler: Optional[RagLLMHandler] = None,
    log_path: Path = LOG_FILE_PATH,
) -> dict[str, Any]:
    """Retrieve relevant chunks, generate a grounded answer, and log the interaction."""
    retrieved = retrieve_relevant_chunks(query=question, top_k=top_k)
    handler = llm_handler or RagLLMHandler()
    generation = handler.generate_answer(question=question, retrieved_chunks=retrieved)

    retrieval_status = (
        "retrieved_relevant"
        if generation["used_chunks"]
        else ("retrieved_below_threshold" if retrieved else "no_results")
    )

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": question,
        "retrieved_chunk_ids": [c["chunk_id"] for c in retrieved],
        "retrieved_texts": [c["text"] for c in retrieved],
        "source_filenames": [c["filename"] for c in retrieved],
        "cosine_distances": [c["cosine_distance"] for c in retrieved],
        "cosine_similarities": [c["cosine_similarity"] for c in retrieved],
        "retrieval_status": retrieval_status,
        "generated_answer": generation["answer"],
        "status": generation["status"],
        "llm_model": generation.get("model", GEMINI_MODEL),
        "embedding_model": HF_EMBEDDING_MODEL,
    }
    append_jsonl_log(log_entry, log_path=log_path)

    return {
        "question": question,
        "answer": generation["answer"],
        "status": generation["status"],
        "retrieval_status": retrieval_status,
        "sources": generation["sources"],
        "retrieved_chunks": retrieved,
        "llm_model": generation.get("model", GEMINI_MODEL),
        "embedding_model": HF_EMBEDDING_MODEL,
    }


def display_query_result(result: dict[str, Any]) -> None:
    """Print the query, grounded answer, and retrieved evidence clearly."""
    print("=" * 72)
    print(f"Question         : {result['question']}")
    print(f"Answer Status    : {result['status']}")
    print(f"Retrieval Status : {result['retrieval_status']}")
    print(f"LLM / Embedding  : {result['llm_model']} | {result['embedding_model']}")
    print("-" * 72)
    print("Generated Answer:")
    print(result["answer"])
    print("-" * 72)
    print(f"Retrieved Chunks ({len(result['retrieved_chunks'])}):")
    if not result["retrieved_chunks"]:
        print("  (none)")
    for idx, chunk in enumerate(result["retrieved_chunks"], start=1):
        print(
            f"\n  [{idx}] Source: {chunk['filename']} | Chunk ID: {chunk['chunk_id']} | "
            f"Cosine Distance: {chunk['cosine_distance']} | "
            f"Cosine Similarity: {chunk['cosine_similarity']}"
        )
        print(f"      Text: {chunk['text']}")
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Task 4: Maintenance Document RAG Assistant (ChromaDB + HuggingFace + Gemini)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Load, chunk, embed, and store documents.")
    ingest_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild the ChromaDB collection from scratch.",
    )

    query_parser = subparsers.add_parser("query", help="Ask a maintenance question.")
    query_parser.add_argument("question", type=str, help="Maintenance question to answer.")
    query_parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help=f"Number of chunks to retrieve (default: {TOP_K}).",
    )

    retrieve_parser = subparsers.add_parser(
        "retrieve", help="Test retrieval only (without calling Gemini)."
    )
    retrieve_parser.add_argument("question", type=str, help="Query text for similarity search.")
    retrieve_parser.add_argument("--top-k", type=int, default=TOP_K)

    args = parser.parse_args()

    try:
        if args.command == "ingest":
            summary = ingest_documents(rebuild=args.rebuild)
            print(json.dumps(summary, indent=2))
            return 0

        if args.command == "retrieve":
            chunks = retrieve_relevant_chunks(query=args.question, top_k=args.top_k)
            print(json.dumps(chunks, indent=2, ensure_ascii=False))
            return 0

        if args.command == "query":
            result = run_query(question=args.question, top_k=args.top_k)
            display_query_result(result)
            return 0

    except EmbeddingModelMismatchError as exc:
        print(f"Embedding model mismatch: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
