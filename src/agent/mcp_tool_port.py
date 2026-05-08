"""MCP-backed ToolPort implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .mcp_client import MCPClientError, MCPHttpClient
from .mcp_config import MCPIntegrationConfig, MCPServerConfig
from .tools_port import ToolPort, ToolSpec


@dataclass(frozen=True)
class MCPToolBinding:
    external_name: str
    server_identifier: str
    internal_name: str


class MCPToolPort:
    """Exposes tools from one or more MCP HTTP servers."""

    def __init__(self, servers: list[MCPServerConfig]) -> None:
        self._servers = [item for item in servers if item.enabled]
        self._clients: dict[str, MCPHttpClient] = {}
        self._bindings: dict[str, MCPToolBinding] = {}
        self._specs: list[ToolSpec] = []
        self._load_tools()

    @classmethod
    def from_config(cls, config: MCPIntegrationConfig) -> "MCPToolPort":
        return cls(config.servers)

    def list_tools(self) -> list[ToolSpec]:
        return list(self._specs)

    def run_tool(self, name: str, arguments: dict) -> dict:
        binding = self._bindings.get(name)
        if binding is None:
            return {"ok": False, "error": f"Unknown MCP tool '{name}'"}

        client = self._clients.get(binding.server_identifier)
        if client is None:
            return {"ok": False, "error": f"MCP client '{binding.server_identifier}' is unavailable"}

        try:
            result = client.call_tool(binding.internal_name, arguments)
        except MCPClientError as exc:
            return {"ok": False, "error": f"MCP call failed: {exc}"}

        is_error = bool(result.get("isError"))
        text_output = _extract_text_output(result)
        if is_error:
            return {
                "ok": False,
                "error": text_output or "MCP tool returned isError=true",
                "mcp_result": result,
            }
        return {
            "ok": True,
            "text": text_output,
            "mcp_result": result,
        }

    def _load_tools(self) -> None:
        specs: list[ToolSpec] = []
        bindings: dict[str, MCPToolBinding] = {}

        for server in self._servers:
            client = MCPHttpClient(
                url=server.url,
                timeout_seconds=server.timeout_seconds,
                protocol_version=server.protocol_version,
                auth_headers=server.auth_headers,
            )
            try:
                tools = client.list_tools()
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[warn] MCP server '{server.identifier}' unavailable "
                    f"at {server.url}: {exc}"
                )
                continue

            self._clients[server.identifier] = client
            include = set(server.include_tools)
            exclude = set(server.exclude_tools)
            for tool in tools:
                internal_name = tool.get("name")
                if not isinstance(internal_name, str) or not internal_name.strip():
                    continue
                internal_name = internal_name.strip()
                if include and internal_name not in include:
                    continue
                if internal_name in exclude:
                    continue

                external_name = f"{server.tool_prefix}{internal_name}"
                if external_name in bindings:
                    continue

                description_raw = tool.get("description")
                description = (
                    description_raw.strip()
                    if isinstance(description_raw, str) and description_raw.strip()
                    else f"MCP tool '{internal_name}' from server '{server.identifier}'"
                )
                schema = _normalize_tool_schema(tool.get("inputSchema"))
                specs.append(
                    ToolSpec(
                        name=external_name,
                        description=description,
                        parameters=schema,
                    )
                )
                bindings[external_name] = MCPToolBinding(
                    external_name=external_name,
                    server_identifier=server.identifier,
                    internal_name=internal_name,
                )

        self._specs = sorted(specs, key=lambda item: item.name)
        self._bindings = bindings


def _normalize_tool_schema(raw: Any) -> dict:
    if isinstance(raw, dict) and raw.get("type") == "object":
        schema = dict(raw)
        if "additionalProperties" not in schema:
            schema["additionalProperties"] = True
        return schema
    return {
        "type": "object",
        "properties": {},
        "additionalProperties": True,
    }


def _extract_text_output(result: dict) -> str:
    content = result.get("content")
    if not isinstance(content, list):
        return ""
    texts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "text":
            continue
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    return "\n".join(texts)
