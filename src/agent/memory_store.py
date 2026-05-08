"""In-memory storage and injection selection for derived memory."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock

from .memory_config import MemoryTypeDefinition


@dataclass(frozen=True)
class MemoryEntry:
    text: str
    relevance: float
    created_at: datetime


@dataclass(frozen=True)
class MemoryCandidate:
    text: str
    relevance: float


def estimate_tokens(text: str) -> int:
    """Approximate token count used for budget-based memory injection."""
    normalized = text.strip()
    if not normalized:
        return 0
    return max(1, len(normalized) // 4)


class MemoryStore:
    """Thread-safe in-memory memory store."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._entries: dict[str, dict[str, list[MemoryEntry]]] = {}

    def add_entries(
        self,
        agent_id: str,
        memory_id: str,
        values: list[MemoryCandidate],
    ) -> list[MemoryCandidate]:
        clean_values = [
            MemoryCandidate(text=item.text.strip(), relevance=item.relevance)
            for item in values
            if item.text.strip()
        ]
        if not clean_values:
            return []

        with self._lock:
            agent_bucket = self._entries.setdefault(agent_id, {})
            bucket = agent_bucket.setdefault(memory_id, [])
            known = {entry.text for entry in bucket}
            now = datetime.now(timezone.utc)
            added: list[MemoryCandidate] = []
            for value in clean_values:
                if value.text in known:
                    continue
                bucket.append(
                    MemoryEntry(
                        text=value.text,
                        relevance=value.relevance,
                        created_at=now,
                    )
                )
                known.add(value.text)
                added.append(value)
            return added

    def clear_agent(self, agent_id: str) -> None:
        with self._lock:
            self._entries.pop(agent_id, None)

    def get_recent_entries(self, agent_id: str, memory_id: str, last_n: int) -> list[MemoryEntry]:
        if last_n <= 0:
            return []
        with self._lock:
            source = list(self._entries.get(agent_id, {}).get(memory_id, []))
        return source[-last_n:]

    def render_for_injection(
        self,
        agent_id: str,
        memory_type: MemoryTypeDefinition,
    ) -> list[MemoryEntry]:
        with self._lock:
            source = list(self._entries.get(agent_id, {}).get(memory_type.identifier, []))

        if not source:
            return []

        if memory_type.injection.strategy == "last_n" and memory_type.injection.last_n:
            selected = source[-memory_type.injection.last_n :]
        else:
            selected = source

        # Keep the most recent memory entries while honoring token budget.
        budget = memory_type.injection.token_budget
        chosen: list[MemoryEntry] = []
        spent = 0
        for entry in reversed(selected):
            entry_cost = estimate_tokens(entry.text)
            if entry_cost <= 0:
                continue
            if spent + entry_cost > budget:
                continue
            chosen.append(entry)
            spent += entry_cost

        chosen.reverse()
        return chosen
