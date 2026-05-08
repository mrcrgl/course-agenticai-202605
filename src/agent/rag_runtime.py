"""Chat-time RAG retrieval and reranking for system-prompt injection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from openai import OpenAI
from qdrant_client import QdrantClient

from .qdrant_ops import embed_texts


@dataclass(frozen=True)
class RAGCandidate:
    text: str
    source: str
    vector_score: float


@dataclass(frozen=True)
class RAGResult:
    text: str
    source: str
    final_score: float
    vector_score: float
    lexical_score: float


@dataclass(frozen=True)
class RAGDebugItem:
    rank: int
    source: str
    final_score: float
    vector_score: float
    lexical_score: float
    text: str


class SimpleReRanker:
    """Simple deterministic reranker stub.

    Uses a weighted combination of vector similarity and lexical overlap.
    """

    def __init__(self, vector_weight: float = 0.8, lexical_weight: float = 0.2) -> None:
        self._vector_weight = vector_weight
        self._lexical_weight = lexical_weight

    def rerank(self, query: str, candidates: list[RAGCandidate]) -> list[RAGResult]:
        query_terms = self._tokenize(query)
        ranked: list[RAGResult] = []
        for candidate in candidates:
            candidate_terms = self._tokenize(candidate.text)
            lexical = self._overlap_score(query_terms, candidate_terms)
            final_score = (self._vector_weight * candidate.vector_score) + (
                self._lexical_weight * lexical
            )
            ranked.append(
                RAGResult(
                    text=candidate.text,
                    source=candidate.source,
                    final_score=final_score,
                    vector_score=candidate.vector_score,
                    lexical_score=lexical,
                )
            )
        ranked.sort(key=lambda item: item.final_score, reverse=True)
        return ranked

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return {token for token in tokens if len(token) >= 3}

    @staticmethod
    def _overlap_score(query_terms: set[str], candidate_terms: set[str]) -> float:
        if not query_terms:
            return 0.0
        if not candidate_terms:
            return 0.0
        overlap = len(query_terms & candidate_terms)
        return overlap / float(len(query_terms))


class ChatRAGRuntime:
    """Retrieves and formats RAG snippets for each user message."""

    def __init__(
        self,
        *,
        client: OpenAI,
        qdrant_client: QdrantClient,
        qdrant_collection: str,
        embedding_model: str,
        reranker: SimpleReRanker,
        top_k: int = 4,
        fetch_k: int = 12,
        score_threshold: float = 0.4,
    ) -> None:
        self._client = client
        self._qdrant_client = qdrant_client
        self._qdrant_collection = qdrant_collection
        self._embedding_model = embedding_model
        self._reranker = reranker
        self._top_k = max(1, top_k)
        self._fetch_k = max(self._top_k, fetch_k)
        self._score_threshold = score_threshold

    def render_injection_block(self, user_message: str) -> tuple[str, list[RAGDebugItem]]:
        query_text = user_message.strip()
        if not query_text:
            return "", []

        candidates = self._retrieve(query_text)
        if not candidates:
            return "", []

        ranked = self._reranker.rerank(query_text, candidates)[: self._top_k]
        if not ranked:
            return "", []

        lines = [
            "Use the following retrieved knowledge as optional supporting context. "
            "If you rely on it, prefer citing its source.",
            "",
            "RetrievedContext:",
        ]
        debug_items: list[RAGDebugItem] = []
        for idx, item in enumerate(ranked, start=1):
            lines.append(f"- ({item.final_score:.2f}) {item.text} [source: {item.source}]")
            debug_items.append(
                RAGDebugItem(
                    rank=idx,
                    source=item.source,
                    final_score=item.final_score,
                    vector_score=item.vector_score,
                    lexical_score=item.lexical_score,
                    text=item.text,
                )
            )
        return "\n".join(lines), debug_items

    def _retrieve(self, query_text: str) -> list[RAGCandidate]:
        try:
            if not self._qdrant_client.collection_exists(collection_name=self._qdrant_collection):
                return []
            query_vector = embed_texts(self._client, self._embedding_model, [query_text])[0]
            response = self._qdrant_client.query_points(
                collection_name=self._qdrant_collection,
                query=query_vector,
                limit=self._fetch_k,
                with_payload=True,
                score_threshold=self._score_threshold,
            )
        except Exception:
            return []

        candidates: list[RAGCandidate] = []
        for point in response.points:
            payload = point.payload or {}
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            source = self._source_label(payload)
            candidates.append(
                RAGCandidate(
                    text=text.strip(),
                    source=source,
                    vector_score=float(point.score),
                )
            )
        return candidates

    @staticmethod
    def _source_label(payload: dict) -> str:
        source = payload.get("source_uri") or payload.get("uri") or payload.get("input_uri")
        source_str = str(source).strip() if source else "unknown"
        page = payload.get("page")
        if isinstance(page, int):
            return f"{source_str}#page={page}"
        return source_str
