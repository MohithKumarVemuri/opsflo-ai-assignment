# Assumptions

## General
- Python 3.10+ is available (verified on Python 3.11.9).
- Google Gemini API access requires a valid `GEMINI_API_KEY` set in `.env` or environment variables.
- When `GEMINI_API_KEY` is not set, all local components (MCP stdio discovery, SQLite queries, file reading, downtime calculation, Hugging Face embeddings, ChromaDB persistence, retrieval, and mocked LLM tests) run deterministically, while live Gemini API calls remain unverified until a key is supplied.

## Task 2: MCP Server + Tool Integration
- Local stdio transport (`mcp.client.stdio`) is the intended transport for single-machine development and evaluation.
- `mcp >= 2.0` renamed `FastMCP` to `MCPServer` (`mcp.server.mcpserver.MCPServer`) and uses snake_case `input_schema` on `Tool` objects; the implementation targets `mcp >= 2.0` while keeping compatibility helpers for result parsing.
- The SQLite database (`database/maintenance.db`) is seeded ahead of time via `database/seed_database.py` and opened strictly in URI read-only mode (`?mode=ro`) by the MCP server.
- Downtime cost calculations use INR (`₹`) as the currency context (`hours * cost_per_hour`).

## Task 4: Retrieval-Based AI Assistant (RAG)
- The documents under `documents/` are demonstration texts only, not manufacturer-approved maintenance procedures.
- Local inference with `sentence-transformers/all-MiniLM-L6-v2` assumes network access on the very first run to download the model weights into the local Hugging Face cache, after which it runs offline without an API token.
- Cosine distance (`hnsw:space = "cosine"`) is used in ChromaDB, where `cosine_similarity = 1 - cosine_distance`.
- `MAX_RELEVANCE_DISTANCE = 1.35` acts as a pre-generation relevance gate so clearly off-topic queries are rejected without asking Gemini to guess.
