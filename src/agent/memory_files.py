"""Filesystem persistence for derived memory entries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

import yaml


@dataclass(frozen=True)
class PersistedMemoryEntry:
    agent_id: str
    memory_id: str
    text: str
    relevance: float
    created_at: datetime


def _parse_datetime(raw: object) -> Optional[datetime]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class MemoryFileRepository:
    """Stores memory entries as one YAML file per entry."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)

    def save_entry(
        self,
        agent_id: str,
        memory_id: str,
        text: str,
        relevance: float,
    ) -> Optional[Path]:
        clean_text = text.strip()
        if not clean_text:
            return None

        created_at = datetime.now(timezone.utc)
        payload = {
            "agent_id": agent_id,
            "memory_id": memory_id,
            "text": clean_text,
            "relevance": relevance,
            "created_at": created_at.isoformat(),
        }

        filename = f"{created_at.strftime('%Y%m%dT%H%M%S%fZ')}_{uuid4().hex}.yaml"
        target = self._root / filename
        with target.open("w", encoding="utf-8") as file_obj:
            yaml.safe_dump(payload, file_obj, sort_keys=False, allow_unicode=False)
        return target

    def load_entries(self, agent_id: str, memory_id: str) -> list[PersistedMemoryEntry]:
        loaded: list[PersistedMemoryEntry] = []
        for path in sorted(self._root.glob("*.yaml")):
            try:
                with path.open("r", encoding="utf-8") as file_obj:
                    raw = yaml.safe_load(file_obj) or {}
            except OSError:
                continue
            if not isinstance(raw, dict):
                continue
            file_agent_id = raw.get("agent_id")
            file_memory_id = raw.get("memory_id")
            file_text = raw.get("text")
            file_relevance = raw.get("relevance")
            file_created_at = _parse_datetime(raw.get("created_at"))
            if file_agent_id != agent_id or file_memory_id != memory_id:
                continue
            if not isinstance(file_text, str) or not file_text.strip() or file_created_at is None:
                continue
            if isinstance(file_relevance, int):
                file_relevance = float(file_relevance)
            if not isinstance(file_relevance, float):
                file_relevance = 1.0
            if file_relevance < 0.0 or file_relevance > 1.0:
                continue
            loaded.append(
                PersistedMemoryEntry(
                    agent_id=str(file_agent_id),
                    memory_id=str(file_memory_id),
                    text=file_text.strip(),
                    relevance=file_relevance,
                    created_at=file_created_at,
                )
            )

        loaded.sort(key=lambda item: item.created_at)
        return loaded

    def list_all_entries(self) -> list[PersistedMemoryEntry]:
        loaded: list[PersistedMemoryEntry] = []
        for path in sorted(self._root.glob("*.yaml")):
            try:
                with path.open("r", encoding="utf-8") as file_obj:
                    raw = yaml.safe_load(file_obj) or {}
            except OSError:
                continue
            if not isinstance(raw, dict):
                continue
            file_agent_id = raw.get("agent_id")
            file_memory_id = raw.get("memory_id")
            file_text = raw.get("text")
            file_relevance = raw.get("relevance")
            file_created_at = _parse_datetime(raw.get("created_at"))
            if not isinstance(file_agent_id, str) or not file_agent_id.strip():
                continue
            if not isinstance(file_memory_id, str) or not file_memory_id.strip():
                continue
            if not isinstance(file_text, str) or not file_text.strip() or file_created_at is None:
                continue
            if isinstance(file_relevance, int):
                file_relevance = float(file_relevance)
            if not isinstance(file_relevance, float):
                file_relevance = 1.0
            if file_relevance < 0.0 or file_relevance > 1.0:
                continue
            loaded.append(
                PersistedMemoryEntry(
                    agent_id=file_agent_id.strip(),
                    memory_id=file_memory_id.strip(),
                    text=file_text.strip(),
                    relevance=file_relevance,
                    created_at=file_created_at,
                )
            )

        loaded.sort(key=lambda item: item.created_at)
        return loaded

    def clear_agent(self, agent_id: str) -> int:
        removed = 0
        for path in self._root.glob("*.yaml"):
            try:
                with path.open("r", encoding="utf-8") as file_obj:
                    raw = yaml.safe_load(file_obj) or {}
            except OSError:
                continue
            if not isinstance(raw, dict):
                continue
            if raw.get("agent_id") != agent_id:
                continue
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
        return removed
