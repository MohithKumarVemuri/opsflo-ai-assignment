# Production Improvements

To promote Task 2 and Task 4 from local assessment prototypes to production services, the following improvements are recommended:

1. **Authentication & Authorization**
   - Move Task 2 from local stdio to authenticated Streamable HTTP / SSE transport with OAuth2/JWT bearer tokens.
   - Enforce per-user or per-role tool allowlists and row-level filtering on maintenance records.

2. **Fine-Grained Permissions & Sandboxing**
   - Run the MCP server in an isolated container with a read-only filesystem mount for `sample_files/` and a dedicated read-only database role in PostgreSQL.
   - Enforce request timeouts, payload size limits, and rate limiting on both MCP tool calls and LLM requests.

3. **Audit Logging & Observability**
   - Emit structured OpenTelemetry traces and centralized audit logs (correlation IDs, user identity, tool name, validated arguments, latency, and status) with PII/secret redaction.

4. **Retrieval Evaluation & Reranking (Task 4)**
   - Build a labeled evaluation set of maintenance Q&A pairs and track Recall@K, MRR, and faithfulness/groundedness scores in CI.
   - Add a cross-encoder reranker (e.g., `BAAI/bge-reranker-base`) after initial vector retrieval (`top_k=10` -> rerank to `top_k=3`) and hybrid BM25 + dense search for exact part numbers and error codes.

5. **Document Versioning & Access Control**
   - Track document content hashes, effective dates, and revision numbers in metadata so superseded manuals are archived rather than retrieved alongside current procedures.
   - Enforce document-level ACLs in vector metadata filters before chunks reach the LLM context.

6. **Monitoring & Alerting**
   - Monitor Gemini API error rates, token usage, latency, empty-retrieval rates, and unsupported-answer rates to detect knowledge-base gaps early.
