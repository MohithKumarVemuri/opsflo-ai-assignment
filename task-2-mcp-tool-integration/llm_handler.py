"""Gemini tool-calling orchestration over discovered MCP tools."""

from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable, Optional

from google import genai
from google.genai import types

from config import GEMINI_MODEL, MAX_TOOL_ROUNDS, validate_gemini_config

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = (
    "You are an industrial maintenance assistant connected to an MCP tool server. "
    "Use the discovered tools whenever a user asks for maintenance records, maintenance "
    "file contents, or downtime cost calculations. For general questions unrelated to those "
    "tools, answer directly without invoking any tool. Never fabricate tool outputs, "
    "records, file contents, or calculations; report only what the tools actually return."
)


def mcp_tools_to_gemini_declarations(mcp_tools: list[Any]) -> list[types.FunctionDeclaration]:
    """Convert live MCP tool definitions into Gemini FunctionDeclaration objects."""
    declarations: list[types.FunctionDeclaration] = []
    for tool in mcp_tools:
        schema = (
            getattr(tool, "input_schema", None)
            or getattr(tool, "inputSchema", None)
            or {"type": "object", "properties": {}}
        )
        declarations.append(
            types.FunctionDeclaration(
                name=tool.name,
                description=getattr(tool, "description", None) or "",
                parameters_json_schema=schema,
            )
        )
    return declarations


def validate_tool_arguments(
    tool_name: str,
    arguments: Any,
    tool_schemas: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Validate tool name against the discovered allowlist and check required/basic schema args."""
    if tool_name not in tool_schemas:
        raise ValueError(f"Tool '{tool_name}' is not in the discovered MCP tool allowlist.")

    if arguments is None:
        args_dict: dict[str, Any] = {}
    elif isinstance(arguments, dict):
        args_dict = dict(arguments)
    else:
        raise ValueError(f"Malformed arguments for tool '{tool_name}': expected object/dict.")

    schema = tool_schemas[tool_name] or {}
    required_fields = schema.get("required") or []
    for req in required_fields:
        if req not in args_dict or args_dict[req] is None:
            raise ValueError(f"Missing required argument '{req}' for tool '{tool_name}'.")

    properties = schema.get("properties") or {}
    unknown_keys = [k for k in args_dict if properties and k not in properties]
    if unknown_keys:
        raise ValueError(
            f"Unexpected argument(s) {unknown_keys} for tool '{tool_name}'."
        )

    return args_dict


class GeminiMCPOrchestrator:
    """Runs a controlled Gemini function-calling loop backed by an MCP tool executor."""

    def __init__(
        self,
        client: Optional[Any] = None,
        model_id: str = GEMINI_MODEL,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> None:
        self._client = client
        self.model_id = model_id
        self.max_rounds = max_rounds

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key, model_id = validate_gemini_config()
        self.model_id = model_id
        self._client = genai.Client(api_key=api_key)
        return self._client

    async def run(
        self,
        user_prompt: str,
        discovered_tools: list[Any],
        mcp_executor: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Execute user_prompt with Gemini using discovered MCP tools and mcp_executor."""
        if not user_prompt or not user_prompt.strip():
            raise ValueError("User prompt must be non-empty.")

        client = self._get_client()
        declarations = mcp_tools_to_gemini_declarations(discovered_tools)
        tool_schemas = {
            t.name: (
                getattr(t, "input_schema", None)
                or getattr(t, "inputSchema", None)
                or {}
            )
            for t in discovered_tools
        }
        tools_config = [types.Tool(function_declarations=declarations)] if declarations else None

        contents: list[Any] = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_prompt.strip())],
            )
        ]
        tool_executions: list[dict[str, Any]] = []

        for round_idx in range(1, self.max_rounds + 1):
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=tools_config,
                temperature=0.1,
            )
            response = client.models.generate_content(
                model=self.model_id,
                contents=contents,
                config=config,
            )

            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                final_text = (getattr(response, "text", None) or "").strip()
                return {
                    "answer": final_text,
                    "model": self.model_id,
                    "rounds": round_idx,
                    "tool_executions": tool_executions,
                }

            # Append model's tool-call turn to conversation history
            if getattr(response, "candidates", None):
                contents.append(response.candidates[0].content)

            response_parts: list[types.Part] = []
            for call in function_calls:
                tool_name = getattr(call, "name", "")
                raw_args = getattr(call, "args", {}) or {}
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        raw_args = None

                try:
                    validated_args = validate_tool_arguments(
                        tool_name=tool_name,
                        arguments=raw_args,
                        tool_schemas=tool_schemas,
                    )
                    mcp_result = await mcp_executor(tool_name, validated_args)
                except Exception as exc:
                    logger.warning("Tool call failed (%s): %s", tool_name, exc)
                    mcp_result = {
                        "status": "error",
                        "error": str(exc),
                        "tool": tool_name,
                    }

                tool_executions.append(
                    {
                        "round": round_idx,
                        "tool": tool_name,
                        "arguments": raw_args,
                        "result": mcp_result,
                    }
                )
                response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"result": mcp_result},
                    )
                )

            contents.append(types.Content(role="user", parts=response_parts))

        return {
            "answer": (
                "Stopped after reaching the maximum number of tool-call rounds "
                f"({self.max_rounds}). See tool_executions for details."
            ),
            "model": self.model_id,
            "rounds": self.max_rounds,
            "tool_executions": tool_executions,
        }
