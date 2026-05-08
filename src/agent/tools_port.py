"""Tool port abstractions and built-in tool implementations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict


class ToolPort(Protocol):
    def list_tools(self) -> list[ToolSpec]:
        """Return all available tool specifications."""

    def run_tool(self, name: str, arguments: dict) -> dict:
        """Execute a tool and return a structured output payload."""


class BuiltinToolPort:
    """Builtin tools: datetime and simple document CRUD/list."""

    def __init__(self, documents_root: Path) -> None:
        self._documents_root = documents_root
        self._documents_root.mkdir(parents=True, exist_ok=True)
        self._tools: dict[str, ToolSpec] = {
            "get_datetime": ToolSpec(
                name="get_datetime",
                description="Get current local datetime in ISO format.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            ),
            "document_create": ToolSpec(
                name="document_create",
                description="Create a document in storage/documents.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "content": {"type": "string"},
                        "overwrite": {"type": "boolean"},
                    },
                    "required": ["name", "content"],
                    "additionalProperties": False,
                },
            ),
            "document_read": ToolSpec(
                name="document_read",
                description="Read a document from storage/documents.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                    },
                    "required": ["name"],
                    "additionalProperties": False,
                },
            ),
            "document_update": ToolSpec(
                name="document_update",
                description="Update an existing document in storage/documents.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["name", "content"],
                    "additionalProperties": False,
                },
            ),
            "document_list": ToolSpec(
                name="document_list",
                description="List documents in storage/documents.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            ),
        }

    def list_tools(self) -> list[ToolSpec]:
        return [self._tools[name] for name in sorted(self._tools.keys())]

    def run_tool(self, name: str, arguments: dict) -> dict:
        if name == "get_datetime":
            return self._get_datetime()
        if name == "document_create":
            return self._document_create(arguments)
        if name == "document_read":
            return self._document_read(arguments)
        if name == "document_update":
            return self._document_update(arguments)
        if name == "document_list":
            return self._document_list()
        return {"ok": False, "error": f"Unknown tool '{name}'"}

    def _safe_document_path(self, name: str) -> Path:
        clean = name.strip()
        if not clean:
            raise ValueError("Document name must not be empty")
        if "/" in clean or "\\" in clean or ".." in clean:
            raise ValueError("Document name must not contain path separators or '..'")
        return self._documents_root / clean

    def _get_datetime(self) -> dict:
        now = datetime.now().astimezone()
        return {
            "ok": True,
            "datetime_iso": now.isoformat(),
            "timezone": str(now.tzinfo),
        }

    def _document_create(self, arguments: dict) -> dict:
        name = arguments.get("name")
        content = arguments.get("content")
        overwrite = bool(arguments.get("overwrite", False))
        if not isinstance(name, str) or not isinstance(content, str):
            return {"ok": False, "error": "Invalid arguments: name/content must be strings"}
        try:
            path = self._safe_document_path(name)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if path.exists() and not overwrite:
            return {"ok": False, "error": "Document already exists. Use overwrite=true to replace."}
        path.write_text(content, encoding="utf-8")
        return {"ok": True, "name": path.name, "bytes": len(content.encode("utf-8"))}

    def _document_read(self, arguments: dict) -> dict:
        name = arguments.get("name")
        if not isinstance(name, str):
            return {"ok": False, "error": "Invalid arguments: name must be a string"}
        try:
            path = self._safe_document_path(name)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not path.exists():
            return {"ok": False, "error": "Document not found"}
        content = path.read_text(encoding="utf-8")
        return {"ok": True, "name": path.name, "content": content}

    def _document_update(self, arguments: dict) -> dict:
        name = arguments.get("name")
        content = arguments.get("content")
        if not isinstance(name, str) or not isinstance(content, str):
            return {"ok": False, "error": "Invalid arguments: name/content must be strings"}
        try:
            path = self._safe_document_path(name)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not path.exists():
            return {"ok": False, "error": "Document not found"}
        path.write_text(content, encoding="utf-8")
        return {"ok": True, "name": path.name, "bytes": len(content.encode("utf-8"))}

    def _document_list(self) -> dict:
        names = sorted(
            path.name
            for path in self._documents_root.glob("*")
            if path.is_file()
        )
        return {"ok": True, "documents": names}
