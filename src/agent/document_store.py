"""Shared document storage operations for tools and MCP server."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentToolSpec:
    name: str
    description: str
    parameters: dict


DOCUMENT_TOOL_SPECS: list[DocumentToolSpec] = [
    DocumentToolSpec(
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
    DocumentToolSpec(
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
    DocumentToolSpec(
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
    DocumentToolSpec(
        name="document_list",
        description="List documents in storage/documents.",
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    ),
]


class DocumentStore:
    def __init__(self, documents_root: Path) -> None:
        self._documents_root = documents_root
        self._documents_root.mkdir(parents=True, exist_ok=True)

    def create(self, *, name: str, content: str, overwrite: bool = False) -> dict:
        try:
            path = self._safe_document_path(name)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if path.exists() and not overwrite:
            return {"ok": False, "error": "Document already exists. Use overwrite=true to replace."}
        path.write_text(content, encoding="utf-8")
        return {"ok": True, "name": path.name, "bytes": len(content.encode("utf-8"))}

    def read(self, *, name: str) -> dict:
        try:
            path = self._safe_document_path(name)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not path.exists():
            return {"ok": False, "error": "Document not found"}
        content = path.read_text(encoding="utf-8")
        return {"ok": True, "name": path.name, "content": content}

    def update(self, *, name: str, content: str) -> dict:
        try:
            path = self._safe_document_path(name)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not path.exists():
            return {"ok": False, "error": "Document not found"}
        path.write_text(content, encoding="utf-8")
        return {"ok": True, "name": path.name, "bytes": len(content.encode("utf-8"))}

    def list_names(self) -> dict:
        names = sorted(
            path.name
            for path in self._documents_root.glob("*")
            if path.is_file()
        )
        return {"ok": True, "documents": names}

    def _safe_document_path(self, name: str) -> Path:
        clean = name.strip()
        if not clean:
            raise ValueError("Document name must not be empty")
        if "/" in clean or "\\" in clean or ".." in clean:
            raise ValueError("Document name must not contain path separators or '..'")
        return self._documents_root / clean
