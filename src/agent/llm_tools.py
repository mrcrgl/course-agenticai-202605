"""LLM response turn execution with tool-calling support."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI

from .tools_port import ToolPort, ToolSpec

MAX_CONSECUTIVE_TOOL_CALLS = 16
DEBUG_ARGS_MAX_CHARS = 160


@dataclass(frozen=True)
class LLMTurnResult:
    response_id: Optional[str]
    assistant_text: str
    tool_calls: int


def _tool_specs_to_openai_tools(specs: list[ToolSpec]) -> list[dict]:
    return [
        {
            "type": "function",
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        }
        for spec in specs
    ]


def _extract_function_calls(response) -> list:
    output = getattr(response, "output", []) or []
    return [item for item in output if getattr(item, "type", "") == "function_call"]


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


def run_turn_with_tools(
    *,
    client: OpenAI,
    model: str,
    user_text: str,
    previous_response_id: Optional[str],
    system_prompt: str,
    tool_port: ToolPort,
    enabled_tool_specs: list[ToolSpec],
) -> LLMTurnResult:
    tools = _tool_specs_to_openai_tools(enabled_tool_specs)
    response = client.responses.create(
        model=model,
        input=user_text,
        previous_response_id=previous_response_id,
        instructions=system_prompt,
        tools=tools,
        parallel_tool_calls=True,
    )
    consecutive_calls = 0

    while True:
        function_calls = _extract_function_calls(response)
        if not function_calls:
            break

        outputs: list[dict] = []
        for call in function_calls:
            if consecutive_calls >= MAX_CONSECUTIVE_TOOL_CALLS:
                raise RuntimeError(
                    f"Tool call limit exceeded ({MAX_CONSECUTIVE_TOOL_CALLS} consecutive calls)"
                )
            consecutive_calls += 1
            name = getattr(call, "name", "")
            call_id = getattr(call, "call_id", "")
            raw_arguments = getattr(call, "arguments", "") or "{}"
            print(
                "[debug] tool call: "
                f"{name} args={_truncate(str(raw_arguments), DEBUG_ARGS_MAX_CHARS)}"
            )
            try:
                arguments = json.loads(raw_arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be a JSON object")
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "error": f"Invalid tool arguments: {exc}"}
            else:
                result = tool_port.run_tool(name, arguments)

            outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(result, ensure_ascii=True),
                }
            )

        response = client.responses.create(
            model=model,
            previous_response_id=getattr(response, "id", None),
            input=outputs,
            instructions=system_prompt,
            tools=tools,
            parallel_tool_calls=True,
        )

    return LLMTurnResult(
        response_id=getattr(response, "id", None),
        assistant_text=str(getattr(response, "output_text", "") or "").strip(),
        tool_calls=consecutive_calls,
    )
