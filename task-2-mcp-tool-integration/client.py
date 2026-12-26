"""MCP Client for Task 2: connects to server.py over stdio, discovers tools, and runs Gemini."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config import GEMINI_MODEL, SERVER_SCRIPT
from llm_handler import GeminiMCPOrchestrator


def _parse_mcp_call_result(result: Any) -> dict[str, Any]:
    """Extract structured JSON or text from an MCP CallToolResult."""
    is_error = bool(getattr(result, "is_error", getattr(result, "isError", False)))
    structured = getattr(
        result, "structured_content", getattr(result, "structuredContent", None)
    )
    if isinstance(structured, dict):
        if is_error and "status" not in structured:
            return {"status": "error", **structured}
        return structured

    texts: list[str] = []
    for item in getattr(result, "content", []) or []:
        text_val = getattr(item, "text", None)
        if text_val is not None:
            texts.append(text_val)

    combined = "\n".join(texts).strip()
    if combined:
        try:
            parsed = json.loads(combined)
            if isinstance(parsed, dict):
                return parsed
            return {"status": "error" if is_error else "success", "data": parsed}
        except json.JSONDecodeError:
            return {
                "status": "error" if is_error else "success",
                "output": combined,
            }

    return {
        "status": "error" if is_error else "success",
        "output": None,
    }


async def discover_server_tools(server_script: Path = SERVER_SCRIPT) -> list[dict[str, Any]]:
    """Connect to the MCP server via stdio and return live discovered tool metadata."""
    if not server_script.exists():
        raise FileNotFoundError(f"MCP server script not found: {server_script}")

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            return [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": getattr(
                        t, "input_schema", getattr(t, "inputSchema", None)
                    ),
                }
                for t in tools_result.tools
            ]


async def run_mcp_query(
    user_prompt: str,
    server_script: Path = SERVER_SCRIPT,
    orchestrator: Optional[GeminiMCPOrchestrator] = None,
) -> dict[str, Any]:
    """Launch MCP server over stdio, discover tools, and run Gemini tool-calling."""
    if not server_script.exists():
        raise FileNotFoundError(f"MCP server script not found: {server_script}")

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
    )
    orch = orchestrator or GeminiMCPOrchestrator(model_id=GEMINI_MODEL)

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            discovered_tools = list(tools_result.tools)

            async def mcp_executor(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                call_result = await session.call_tool(tool_name, arguments=arguments)
                return _parse_mcp_call_result(call_result)

            execution = await orch.run(
                user_prompt=user_prompt,
                discovered_tools=discovered_tools,
                mcp_executor=mcp_executor,
            )
            execution["discovered_tools"] = [t.name for t in discovered_tools]
            return execution


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Task 2 MCP Client: live tool discovery + Gemini function calling"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("discover", help="Connect to MCP server and list discovered tools.")

    ask_parser = subparsers.add_parser("ask", help="Send a prompt to Gemini with MCP tools.")
    ask_parser.add_argument("prompt", type=str, help="User question or instruction.")

    args = parser.parse_args()

    try:
        if args.command == "discover":
            tools = asyncio.run(discover_server_tools())
            print(json.dumps({"discovered_tools": tools}, indent=2))
            return 0

        if args.command == "ask":
            result = asyncio.run(run_mcp_query(args.prompt))
            print("=" * 72)
            print(f"Prompt           : {args.prompt}")
            print(f"Model            : {result['model']}")
            print(f"Discovered Tools : {', '.join(result['discovered_tools'])}")
            print(f"Tool Rounds      : {result['rounds']}")
            print("-" * 72)
            print("Tool Executions:")
            if not result["tool_executions"]:
                print("  (none)")
            else:
                print(json.dumps(result["tool_executions"], indent=2, ensure_ascii=False))
            print("-" * 72)
            print("Final Answer:")
            print(result["answer"])
            print("=" * 72)
            return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
