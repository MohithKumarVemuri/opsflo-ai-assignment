"""Integration tests for Task 2 MCP client-server discovery, execution, and Gemini loop."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TASK_DIR = Path(__file__).resolve().parent.parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from client import discover_server_tools, run_mcp_query
from database.seed_database import seed_database
from llm_handler import GeminiMCPOrchestrator, validate_tool_arguments


class _FakeModels:
    """Deterministic fake Gemini models endpoint for unit/integration testing."""

    def __init__(self, script: list[dict]):
        self._script = list(script)
        self.calls: list[dict] = []

    def generate_content(self, model: str, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        step = self._script.pop(0)
        if "function_call" in step:
            fc = SimpleNamespace(
                name=step["function_call"]["name"],
                args=step["function_call"]["args"],
            )
            content_obj = SimpleNamespace(role="model", parts=[SimpleNamespace(function_call=fc)])
            return SimpleNamespace(
                function_calls=[fc],
                candidates=[SimpleNamespace(content=content_obj)],
                text=None,
            )
        return SimpleNamespace(
            function_calls=[],
            candidates=[],
            text=step.get("text", ""),
        )


class _FakeGeminiClient:
    def __init__(self, script: list[dict]):
        self.models = _FakeModels(script)


@pytest.fixture(autouse=True)
def ensure_seeded_db():
    seed_database()


def test_live_mcp_tool_discovery():
    import asyncio

    tools = asyncio.run(discover_server_tools())
    names = {t["name"] for t in tools}
    assert names == {
        "query_maintenance_records",
        "read_maintenance_file",
        "calculate_downtime",
    }


def test_mcp_end_to_end_calculator_with_mocked_gemini():
    import asyncio

    fake_client = _FakeGeminiClient(
        [
            {
                "function_call": {
                    "name": "calculate_downtime",
                    "args": {"hours": 5, "cost_per_hour": 2000},
                }
            },
            {"text": "The total downtime cost for 5 hours at ₹2,000/hour is ₹10,000.00."},
        ]
    )
    orch = GeminiMCPOrchestrator(client=fake_client, model_id="gemini-2.5-flash")
    result = asyncio.run(
        run_mcp_query(
            "Calculate downtime cost for 5 hours at 2000 INR per hour.",
            orchestrator=orch,
        )
    )

    assert len(result["tool_executions"]) == 1
    exec_record = result["tool_executions"][0]
    assert exec_record["tool"] == "calculate_downtime"
    assert exec_record["result"]["status"] == "success"
    assert exec_record["result"]["total_cost"] == 10000.0
    assert "10,000" in result["answer"]


def test_mcp_end_to_end_sql_high_priority_with_mocked_gemini():
    import asyncio

    fake_client = _FakeGeminiClient(
        [
            {
                "function_call": {
                    "name": "query_maintenance_records",
                    "args": {"priority": "High"},
                }
            },
            {"text": "Found high-priority maintenance records from SQLite."},
        ]
    )
    orch = GeminiMCPOrchestrator(client=fake_client, model_id="gemini-2.5-flash")
    result = asyncio.run(
        run_mcp_query(
            "Show all maintenance records with high priority.",
            orchestrator=orch,
        )
    )

    assert len(result["tool_executions"]) == 1
    tool_res = result["tool_executions"][0]["result"]
    assert tool_res["status"] == "success"
    assert tool_res["row_count"] >= 1
    assert all(r["priority"] == "High" for r in tool_res["records"])


def test_mcp_unrelated_question_invokes_no_tool():
    import asyncio

    fake_client = _FakeGeminiClient(
        [{"text": "The capital of France is Paris."}]
    )
    orch = GeminiMCPOrchestrator(client=fake_client, model_id="gemini-2.5-flash")
    result = asyncio.run(
        run_mcp_query("What is the capital of France?", orchestrator=orch)
    )

    assert result["tool_executions"] == []
    assert "Paris" in result["answer"]


def test_validate_tool_arguments_rejects_malformed_and_unknown():
    schemas = {
        "calculate_downtime": {
            "type": "object",
            "properties": {"hours": {"type": "number"}, "cost_per_hour": {"type": "number"}},
            "required": ["hours", "cost_per_hour"],
        }
    }
    with pytest.raises(ValueError, match="allowlist"):
        validate_tool_arguments("delete_all_records", {}, schemas)

    with pytest.raises(ValueError, match="Missing required argument"):
        validate_tool_arguments("calculate_downtime", {"hours": 5}, schemas)

    with pytest.raises(ValueError, match="Malformed arguments"):
        validate_tool_arguments("calculate_downtime", "not-a-dict", schemas)

    with pytest.raises(ValueError, match="Unexpected argument"):
        validate_tool_arguments(
            "calculate_downtime", {"hours": 5, "cost_per_hour": 100, "extra": 1}, schemas
        )


def test_unavailable_mcp_server_raises_clear_error(tmp_path: Path):
    import asyncio

    missing_server = tmp_path / "missing_server.py"
    with pytest.raises(FileNotFoundError, match="MCP server script not found"):
        asyncio.run(discover_server_tools(server_script=missing_server))


def _has_real_gemini_key() -> bool:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key and key != "replace_with_your_key")


@pytest.mark.skipif(
    not _has_real_gemini_key(),
    reason="Real Gemini API key (GEMINI_API_KEY) is not configured.",
)
def test_real_gemini_to_mcp_end_to_end():
    import asyncio

    result = asyncio.run(
        run_mcp_query("Calculate the downtime cost for 5 hours at 2000 per hour.")
    )
    assert any(e["tool"] == "calculate_downtime" for e in result["tool_executions"])
    assert "10,000" in result["answer"] or "10000" in result["answer"]
