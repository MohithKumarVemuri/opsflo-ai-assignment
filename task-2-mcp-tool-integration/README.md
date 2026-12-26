# Task 2 — MCP Server + Tool Integration

An independent Python application demonstrating a real **Model Context Protocol (MCP)** server (`server.py`) and client (`client.py`) over **stdio** transport, integrated with **Google Gemini** (`google-genai`) for live tool discovery, schema-driven function calling, and controlled tool execution.

## Architecture

1. **MCP Server (`server.py`)**: Uses the official Python `mcp` SDK (`MCPServer`, the `mcp >= 2.0` successor to `FastMCP`) over `stdio` transport and registers exactly three tools:
   - `query_maintenance_records`: Read-only parameterized SQLite queries on `maintenance_records`.
   - `read_maintenance_file`: UTF-8 text file reader restricted to `sample_files/`.
   - `calculate_downtime`: Deterministic downtime cost calculation (`hours * cost_per_hour` in INR).
2. **MCP Client (`client.py`)**: Launches `server.py` as a subprocess over stdio, establishes a `ClientSession`, dynamically discovers live tool names, descriptions, and JSON schemas (`session.list_tools()`), and passes them to `llm_handler.py`.
3. **Gemini Orchestrator (`llm_handler.py`)**: Converts discovered MCP schemas into `google.genai.types.FunctionDeclaration` objects, runs a bounded tool-calling loop (`MAX_TOOL_ROUNDS=5`), validates tool names against the discovered allowlist and arguments against the MCP schema, executes tools via `session.call_tool()`, and sends real MCP results back to Gemini for final synthesis.

## Security Restrictions

- **SQLite (`tools/sql_tool.py`)**:
  - Opened strictly in URI read-only mode (`?mode=ro`).
  - Exposes structured, parameterized filters (`priority`, `status`, `equipment_name`, `category`, `limit`).
  - Rejects SQL injection payloads, multiple statements, comments, non-`SELECT` statements, and any table other than `maintenance_records`.
- **File Reader (`tools/file_tool.py`)**:
  - Scoped strictly to `sample_files/`.
  - Rejects absolute paths, `..`, directory separators, symlinks escaping `sample_files/`, missing files, empty files, and non-UTF-8 files.
- **Calculator (`tools/calculator_tool.py`)**:
  - Rejects negative numbers, `NaN`, `Inf`, booleans, `None`, and non-numeric values.
  - Never uses `eval()`, `exec()`, or model-generated code.

## Local Setup & Commands

From `task-2-mcp-tool-integration/`:

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Seed the SQLite database (12 realistic maintenance records)
python database/seed_database.py

# 3. Verify live MCP tool discovery over stdio (no API key required)
python client.py discover

# 4. Run an end-to-end Gemini + MCP query (requires GEMINI_API_KEY in .env)
python client.py ask "Calculate downtime cost for 5 hours at 2000 INR per hour."
python client.py ask "Show all maintenance records with high priority."
python client.py ask "Read maintenance.txt and summarize pending observations."

# 5. Run automated tests
pytest -v
```

## Sample Outputs

See [sample_outputs/](sample_outputs/) for captured outputs from live MCP tool discovery and tool execution.
