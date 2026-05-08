"""Dedicated MCP HTTP server for document_* tools."""

from __future__ import annotations

from pathlib import Path

from .document_store import DocumentStore


def serve_documents_mcp_server(
    *,
    documents_root: Path,
    host: str = "127.0.0.1",
    port: int = 7001,
    path: str = "/mcp",
) -> int:
    try:
        from fastmcp import FastMCP
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Missing dependency 'fastmcp'. Install with: pip install fastmcp"
        ) from exc

    store = DocumentStore(documents_root)
    mcp = FastMCP(name="documents")

    @mcp.tool(name="document_create")
    def document_create(name: str, content: str, overwrite: bool = False) -> dict:
        """Create a document in storage/documents."""
        return store.create(name=name, content=content, overwrite=overwrite)

    @mcp.tool(name="document_read")
    def document_read(name: str) -> dict:
        """Read a document from storage/documents."""
        return store.read(name=name)

    @mcp.tool(name="document_update")
    def document_update(name: str, content: str) -> dict:
        """Update an existing document in storage/documents."""
        return store.update(name=name, content=content)

    @mcp.tool(name="document_list")
    def document_list() -> dict:
        """List documents in storage/documents."""
        return store.list_names()

    print(
        "[debug] starting documents MCP server "
        f"host={host} port={port} path={path} root={documents_root}"
    )
    mcp.run(transport="http", host=host, port=port, path=path)
    return 0
