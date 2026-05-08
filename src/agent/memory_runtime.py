"""Async memory derivation and prompt injection runtime."""

from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from typing import Optional

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from .memory_config import MemoryTypeDefinition
from .memory_files import MemoryFileRepository
from .memory_store import MemoryCandidate, MemoryEntry, MemoryStore, estimate_tokens
from .qdrant_ops import DEFAULT_COLLECTION, DEFAULT_EMBEDDING_MODEL, embed_texts


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class InjectionDebugItem:
    memory_type: str
    strategy: str
    score: float
    text: str


def _coerce_relevance(raw: object) -> Optional[float]:
    if isinstance(raw, int):
        raw = float(raw)
    if not isinstance(raw, float):
        return None
    if raw < 0.0 or raw > 1.0:
        return None
    return raw


def _normalize_lines(output_text: str) -> list[MemoryCandidate]:
    lines: list[MemoryCandidate] = []
    for raw_line in output_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("- "):
            line = line[2:].strip()
        elif line.startswith("* "):
            line = line[2:].strip()
        if line:
            lines.append(MemoryCandidate(text=line, relevance=1.0))
    return lines


def _parse_memory_entries(output_text: str) -> list[MemoryCandidate]:
    raw = output_text.strip()
    if not raw:
        return []

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("memories"), list):
            memories = parsed["memories"]
            parsed_items: list[MemoryCandidate] = []
            for item in memories:
                if isinstance(item, str) and item.strip():
                    parsed_items.append(MemoryCandidate(text=item.strip(), relevance=1.0))
                    continue
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                relevance = _coerce_relevance(item.get("relevance"))
                if relevance is None:
                    continue
                parsed_items.append(MemoryCandidate(text=text.strip(), relevance=relevance))
            return parsed_items
    except json.JSONDecodeError:
        pass

    return _normalize_lines(raw)


def _messages_to_text(messages: list[ChatMessage]) -> str:
    rendered = []
    for message in messages:
        rendered.append(f"{message.role.upper()}: {message.content.strip()}")
    return "\n".join(rendered)


def _previous_memory_to_text(entries: list[MemoryEntry]) -> str:
    if not entries:
        return ""
    lines = [f"- ({entry.relevance:.2f}) {entry.text}" for entry in entries]
    return "\n".join(lines)


class MemoryRuntime:
    """Coordinates async derivation and prompt injection for memory types."""

    def __init__(
        self,
        client: OpenAI,
        memory_types: dict[str, MemoryTypeDefinition],
        repository: MemoryFileRepository,
        qdrant_client: QdrantClient,
        qdrant_collection: str = DEFAULT_COLLECTION,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self._client = client
        self._memory_types = memory_types
        self._repository = repository
        self._qdrant_client = qdrant_client
        self._qdrant_collection = qdrant_collection
        self._embedding_model = embedding_model
        self._store = MemoryStore()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory-derive")
        self._lock = Lock()
        self._latest_future: Optional[Future[None]] = None
        self._loaded_agents: set[str] = set()

    def submit_derivation(
        self,
        agent_id: str,
        messages: list[ChatMessage],
        allowed_memory_ids: list[str],
    ) -> None:
        self._ensure_agent_loaded(agent_id, allowed_memory_ids)
        snapshot = [ChatMessage(role=item.role, content=item.content) for item in messages]
        if not snapshot:
            return

        future = self._executor.submit(
            self._derive_all,
            agent_id,
            snapshot,
            list(allowed_memory_ids),
        )
        with self._lock:
            self._latest_future = future

    def wait_for_pending(self) -> None:
        with self._lock:
            future = self._latest_future
        if future is None:
            return
        future.result(timeout=None)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def clear_memory(self, agent_id: str) -> int:
        self._store.clear_agent(agent_id)
        return self._repository.clear_agent(agent_id)

    def render_injection_block(
        self,
        agent_id: str,
        allowed_memory_ids: list[str],
        user_message: Optional[str] = None,
    ) -> tuple[str, list[InjectionDebugItem]]:
        self._ensure_agent_loaded(agent_id, allowed_memory_ids)
        sections: list[str] = []
        debug_items: list[InjectionDebugItem] = []
        for memory_id in sorted(set(allowed_memory_ids)):
            if memory_id not in self._memory_types:
                continue
            memory_type = self._memory_types[memory_id]
            if memory_type.injection.strategy == "rag":
                rag_results = self._rag_query(
                    agent_id=agent_id,
                    memory_type=memory_type,
                    user_message=user_message or "",
                )
                if not rag_results:
                    continue
                section_lines = [f"Memory[{memory_type.identifier}]"]
                spent = 0
                for text, score in rag_results:
                    cost = estimate_tokens(text)
                    if spent + cost > memory_type.injection.token_budget:
                        continue
                    spent += cost
                    section_lines.append(f"- ({score:.2f}) {text}")
                    debug_items.append(
                        InjectionDebugItem(
                            memory_type=memory_type.identifier,
                            strategy="rag",
                            score=score,
                            text=text,
                        )
                    )
                if len(section_lines) > 1:
                    sections.append("\n".join(section_lines))
            else:
                entries = self._store.render_for_injection(agent_id, memory_type)
                if not entries:
                    continue
                section_lines = [f"Memory[{memory_type.identifier}]"]
                for entry in entries:
                    section_lines.append(f"- ({entry.relevance:.2f}) {entry.text}")
                    debug_items.append(
                        InjectionDebugItem(
                            memory_type=memory_type.identifier,
                            strategy="last_n",
                            score=entry.relevance,
                            text=entry.text,
                        )
                    )
                sections.append("\n".join(section_lines))

        if not sections:
            return "", []

        return (
            "Use the following derived memory as supporting context. "
            "Treat these as fallible summaries and prefer user corrections.\n\n"
            + "\n\n".join(sections),
            debug_items,
        )

    def _ensure_agent_loaded(self, agent_id: str, allowed_memory_ids: list[str]) -> None:
        with self._lock:
            if agent_id in self._loaded_agents:
                return

        for memory_id in sorted(set(allowed_memory_ids)):
            memory_type = self._memory_types.get(memory_id)
            if memory_type is None:
                continue
            entries = self._repository.load_entries(agent_id, memory_type.identifier)
            if entries:
                self._store.add_entries(
                    agent_id,
                    memory_type.identifier,
                    [
                        MemoryCandidate(text=entry.text, relevance=entry.relevance)
                        for entry in entries
                    ],
                )

        with self._lock:
            self._loaded_agents.add(agent_id)

    def _rag_query(
        self,
        *,
        agent_id: str,
        memory_type: MemoryTypeDefinition,
        user_message: str,
    ) -> list[tuple[str, float]]:
        query_text = user_message.strip()
        if not query_text:
            return []
        try:
            if not self._qdrant_client.collection_exists(collection_name=self._qdrant_collection):
                return []

            query_vector = embed_texts(
                client=self._client,
                model=self._embedding_model,
                texts=[query_text],
            )[0]
            response = self._qdrant_client.query_points(
                collection_name=self._qdrant_collection,
                query=query_vector,
                query_filter=Filter(
                    must=[
                        FieldCondition(
                            key="memory_type",
                            match=MatchValue(value=memory_type.identifier),
                        ),
                        FieldCondition(
                            key="agent_id",
                            match=MatchValue(value=agent_id),
                        ),
                    ]
                ),
                limit=memory_type.injection.top_k or 5,
                with_payload=True,
                score_threshold=0.4,
            )
        except Exception:
            return []

        reranked: list[tuple[str, float]] = []
        for point in response.points:
            payload = point.payload or {}
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            memory_relevance = payload.get("relevance", 1.0)
            if isinstance(memory_relevance, int):
                memory_relevance = float(memory_relevance)
            if not isinstance(memory_relevance, float):
                memory_relevance = 1.0
            if memory_relevance < 0.0:
                memory_relevance = 0.0
            if memory_relevance > 1.0:
                memory_relevance = 1.0

            user_match_score = float(point.score)
            final_score = (0.7 * user_match_score) + (0.3 * memory_relevance)
            reranked.append((text.strip(), final_score))

        reranked.sort(key=lambda item: item[1], reverse=True)
        top_k = memory_type.injection.top_k or 5
        return reranked[:top_k]

    def _derive_all(
        self,
        agent_id: str,
        messages: list[ChatMessage],
        allowed_memory_ids: list[str],
    ) -> None:
        self._ensure_agent_loaded(agent_id, allowed_memory_ids)
        for memory_id in sorted(set(allowed_memory_ids)):
            if memory_id not in self._memory_types:
                continue
            memory_type = self._memory_types[memory_id]
            message_window = messages[-memory_type.derivation.max_messages :]
            if not message_window:
                continue
            previous_entries: list[MemoryEntry] = []
            if memory_type.derivation.inject_previous_memory:
                previous_entries = self._store.get_recent_entries(
                    agent_id,
                    memory_type.identifier,
                    memory_type.derivation.previous_memory_last_n,
                )
            entries = self._derive_for_type(
                memory_type,
                message_window,
                previous_entries,
            )
            qualified = [
                item
                for item in entries
                if item.relevance >= memory_type.derivation.score_threshold
            ]
            added = self._store.add_entries(agent_id, memory_type.identifier, qualified)
            for item in added:
                self._repository.save_entry(
                    agent_id,
                    memory_type.identifier,
                    item.text,
                    item.relevance,
                )

    def _derive_for_type(
        self,
        memory_type: MemoryTypeDefinition,
        message_window: list[ChatMessage],
        previous_entries: list[MemoryEntry],
    ) -> list[MemoryCandidate]:
        transcript = _messages_to_text(message_window)
        previous_memory_block = ""
        if previous_entries:
            previous_memory_block = (
                "Existing memory entries for this memory type:\n"
                f"{_previous_memory_to_text(previous_entries)}\n\n"
            )
        derivation_prompt = (
            f"{memory_type.derivation.prompt}\n\n"
            "Return only a JSON object with this exact shape:\n"
            "{\"memories\": [{\"text\": \"memory 1\", \"relevance\": 0.93}]}\n"
            "- Return only NEW or UPDATED memory information.\n"
            "- Do not repeat existing memory entries that remain unchanged.\n"
            "- If existing memory already covers everything, return an empty list.\n"
            "- Extract memory only from USER messages.\n"
            "- Ignore ASSISTANT messages completely.\n"
            "- If a memory is supported only by assistant text, do not include it.\n"
            "- If no user-grounded memory exists, return an empty list.\n"
            "- Keep memories concise and concrete.\n"
            "- Omit temporary or irrelevant details.\n"
            "- Relevance must be a float from 0.0 to 1.0.\n"
            "- Return an empty list when no new memory should be stored.\n\n"
            f"{previous_memory_block}"
            "Conversation messages:\n"
            f"{transcript}"
        )

        try:
            response = self._client.responses.create(
                model=memory_type.derivation.model,
                input=derivation_prompt,
            )
        except Exception:
            return []

        output_text = getattr(response, "output_text", "") or ""
        return _parse_memory_entries(str(output_text))
