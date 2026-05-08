"""MCP client wrapper using the official MCP Python SDK."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, Optional

import httpx


class MCPClientError(Exception):
    """Raised for MCP protocol/client errors."""


class MCPHttpClient:
    """Synchronous wrapper around MCP streamable HTTP client primitives.

    Uses the official MCP SDK transport and session handling to stay protocol-conformant.
    """

    def __init__(
        self,
        *,
        url: str,
        timeout_seconds: float,
        protocol_version: str,
        auth_headers: Optional[dict[str, str]] = None,
        client_name: str = "openai-chat-cli",
        client_version: str = "0.1.0",
    ) -> None:
        self._url = url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._protocol_version = protocol_version
        self._auth_headers = dict(auth_headers or {})
        self._client_name = client_name
        self._client_version = client_version
        self._initialized = False

    def connect(self) -> None:
        # We perform session initialization lazily for each operation.
        # This marks the backend as ready and keeps external behavior unchanged.
        self._initialized = True

    def close(self) -> None:
        self._initialized = False

    def list_tools(self) -> list[dict]:
        self.connect()
        return asyncio.run(self._list_tools_async())

    def call_tool(self, name: str, arguments: dict) -> dict:
        self.connect()
        return asyncio.run(self._call_tool_async(name, arguments))

    async def _list_tools_async(self) -> list[dict]:
        _load_mcp_runtime()
        try:
            async with self._open_session() as client_session:
                response = await client_session.list_tools()
                tools = getattr(response, "tools", [])
                out: list[dict] = []
                for tool in tools:
                    name = getattr(tool, "name", None)
                    if not isinstance(name, str) or not name.strip():
                        continue
                    description = getattr(tool, "description", "") or ""
                    input_schema = getattr(tool, "inputSchema", None)
                    if input_schema is None:
                        input_schema = getattr(tool, "input_schema", None)
                    if not isinstance(input_schema, dict):
                        input_schema = {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": True,
                        }
                    out.append(
                        {
                            "name": name.strip(),
                            "description": str(description).strip(),
                            "inputSchema": input_schema,
                        }
                    )
                return out
        except Exception as exc:  # noqa: BLE001
            raise MCPClientError(f"MCP list_tools failed: {_format_exception(exc)}") from exc

    async def _call_tool_async(self, name: str, arguments: dict) -> dict:
        _load_mcp_runtime()
        try:
            async with self._open_session() as client_session:
                response = await client_session.call_tool(name=name, arguments=arguments)
                return _normalize_call_tool_result(response)
        except Exception as exc:  # noqa: BLE001
            raise MCPClientError(
                f"MCP call_tool '{name}' failed: {_format_exception(exc)}"
            ) from exc

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": self._protocol_version,
            "User-Agent": f"{self._client_name}/{self._client_version}",
        }
        headers.update(self._auth_headers)
        return headers

    def _build_httpx_client(self) -> httpx.AsyncClient:
        timeout = httpx.Timeout(self._timeout_seconds)
        return httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers=self._build_headers(),
        )

    @asynccontextmanager
    async def _open_session(self):
        client_session_cls, streamable_http_client = _load_mcp_runtime()
        async with self._build_httpx_client() as http_client:
            async with streamable_http_client(self._url, http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with client_session_cls(read_stream, write_stream) as session:
                    await session.initialize()
                    yield session


def _load_mcp_runtime():
    try:
        from mcp import ClientSession
    except Exception as exc:  # noqa: BLE001
        raise MCPClientError(
            "Missing MCP dependency. Install with: pip install mcp"
        ) from exc
    try:
        from mcp.client.streamable_http import streamable_http_client
    except Exception:
        try:
            from mcp.client.streamable_http import streamablehttp_client as streamable_http_client
        except Exception as exc:  # noqa: BLE001
            raise MCPClientError(
                "MCP streamable HTTP client import failed. "
                "Expected `mcp.client.streamable_http.streamable_http_client`."
            ) from exc
    return ClientSession, streamable_http_client


def _normalize_call_tool_result(response: Any) -> dict:
    is_error = bool(getattr(response, "isError", False))
    content_blocks = getattr(response, "content", [])
    content: list[dict] = []
    if isinstance(content_blocks, list):
        for block in content_blocks:
            block_type = getattr(block, "type", None)
            if isinstance(block_type, str) and block_type == "text":
                text = getattr(block, "text", "")
                if isinstance(text, str):
                    content.append({"type": "text", "text": text})
            else:
                try:
                    content.append({"type": str(block_type or "unknown"), "value": str(block)})
                except Exception:  # noqa: BLE001
                    content.append({"type": "unknown", "value": "<unserializable>"})

    structured = getattr(response, "structuredContent", None)
    if structured is None:
        structured = getattr(response, "structured_content", None)

    return {
        "isError": is_error,
        "content": content,
        "structuredContent": structured,
    }


def _format_exception(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        body = _truncate((response.text or "").strip(), 2000)
        if body:
            return (
                f"{exc} | status={response.status_code} "
                f"url={response.request.url} response_body={body}"
            )
        return f"{exc} | status={response.status_code} url={response.request.url}"
    return str(exc)


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 3]}..."
