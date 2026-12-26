# Architecture Overview

Task 2 and Task 4 are implemented as two completely independent Python applications.

## Task 2: MCP Server + Tool Integration

```mermaid
flowchart TD
    User["User Prompt (CLI: client.py ask)"] --> Client["MCP Client (client.py)"]
    Client -->|"Launch subprocess via stdio"| Server["MCP Server (server.py / MCPServer)"]
    Server -->|"list_tools(): name, description, input_schema"| Client
    Client -->|"Convert MCP schemas to FunctionDeclaration"| Gemini["Google Gemini (llm_handler.py)"]
    Gemini -->|"Function call or direct text"| Client
    Client -->|"Validate against allowlist & schema"| Exec{"Tool Call?"}
    Exec -->|"Yes: session.call_tool()"| Server
    Server --> SQL["tools/sql_tool.py (SQLite ?mode=ro)"]
    Server --> File["tools/file_tool.py (sample_files/ only)"]
    Server --> Calc["tools/calculator_tool.py (hours * cost_per_hour)"]
    SQL -->|"Structured JSON result"| Server
    File -->|"Structured JSON result"| Server
    Calc -->|"Structured JSON result"| Server
    Server -->|"CallToolResult"| Client
    Client -->|"Part.from_function_response()"| Gemini
    Gemini -->|"Final synthesized response"| User
    Exec -->|"No"| User
```

## Task 4: Retrieval-Based AI Assistant (RAG)

```mermaid
flowchart LR
    subgraph OfflineIngestion["Offline Ingestion (main.py ingest)"]
        Docs["documents/*.txt"] --> Loader["document_loader.py (LangChain Document)"]
        Loader --> Chunker["chunking.py (RecursiveCharacterTextSplitter 500/50)"]
        Chunker --> Embedder["embeddings.py (all-MiniLM-L6-v2)"]
        Embedder --> Chroma["vector_store.py (ChromaDB vector_db/)"]
    end

    subgraph QueryTime["Query Time (main.py query)"]
        Q["User Question"] --> QEmbed["embeddings.py (all-MiniLM-L6-v2)"]
        QEmbed --> Retriever["retriever.py (Top-K=3 Cosine Search)"]
        Chroma --> Retriever
        Retriever --> Gate{"Relevant chunks within distance threshold?"}
        Gate -->|"No"| Reject["Return exact insufficient-info message"]
        Gate -->|"Yes"| Prompt["prompts.py (Untrusted-context grounding prompt)"]
        Prompt --> Gen["llm_handler.py (Google Gemini)"]
        Gen --> Out["Display answer + chunks + append logs/rag_queries.jsonl"]
        Reject --> Out
    end
```
