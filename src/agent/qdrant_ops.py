"""Qdrant vector operations for memory ingestion and maintenance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import sqrt
from typing import Iterable
from uuid import uuid4

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .memory_files import PersistedMemoryEntry

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_COLLECTION = "agent_memory"


@dataclass(frozen=True)
class SimilarityResult:
    text: str
    score: float


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sqrt(sum(x * x for x in a))
    norm_b = sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class PairSimilarityResult:
    vector_a: list[float]
    vector_b: list[float]
    score: float


def embed_texts(client: OpenAI, model: str, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    response = client.embeddings.create(model=model, input=texts)
    vectors_by_index = {item.index: item.embedding for item in response.data}
    return [list(vectors_by_index[idx]) for idx in range(len(texts))]


def ensure_collection(client: QdrantClient, collection_name: str, vector_size: int) -> None:
    if client.collection_exists(collection_name=collection_name):
        return
    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
    except Exception:  # noqa: BLE001
        # Parallel ingest workers may race on first collection creation.
        if not client.collection_exists(collection_name=collection_name):
            raise


def clear_collection(client: QdrantClient, collection_name: str) -> bool:
    if not client.collection_exists(collection_name=collection_name):
        return False
    client.delete_collection(collection_name=collection_name)
    return True


def ingest_memory_entries(
    *,
    openai_client: OpenAI,
    qdrant_client: QdrantClient,
    embedding_model: str,
    collection_name: str,
    entries: list[PersistedMemoryEntry],
    source_of_information: str,
) -> int:
    if not entries:
        return 0

    texts = [entry.text for entry in entries]
    vectors = embed_texts(openai_client, embedding_model, texts)
    ensure_collection(
        client=qdrant_client,
        collection_name=collection_name,
        vector_size=len(vectors[0]),
    )

    ingestion_date = datetime.now(timezone.utc).isoformat()
    points: list[PointStruct] = []
    for entry, vector in zip(entries, vectors):
        payload = {
            "text": entry.text,
            "relevance": entry.relevance,
            "memory_type": entry.memory_id,
            "agent_id": entry.agent_id,
            "source_of_information": source_of_information,
            "source_created_at": entry.created_at.isoformat(),
            "ingestion_date": ingestion_date,
        }
        points.append(PointStruct(id=str(uuid4()), vector=vector, payload=payload))

    qdrant_client.upsert(collection_name=collection_name, points=points)
    return len(points)


def similarity_against_baked_strings(
    *,
    openai_client: OpenAI,
    embedding_model: str,
    query: str,
    baked_strings: Iterable[str],
) -> list[SimilarityResult]:
    targets = list(baked_strings)
    vectors = embed_texts(openai_client, embedding_model, [query, *targets])
    if len(vectors) < 2:
        return []
    query_vector = vectors[0]
    results: list[SimilarityResult] = []
    for idx, target in enumerate(targets, start=1):
        results.append(
            SimilarityResult(
                text=target,
                score=_cosine_similarity(query_vector, vectors[idx]),
            )
        )
    results.sort(key=lambda item: item.score, reverse=True)
    return results


def pair_similarity(
    *,
    openai_client: OpenAI,
    embedding_model: str,
    text_a: str,
    text_b: str,
) -> PairSimilarityResult:
    vectors = embed_texts(openai_client, embedding_model, [text_a, text_b])
    vector_a = vectors[0] if vectors else []
    vector_b = vectors[1] if len(vectors) > 1 else []
    return PairSimilarityResult(
        vector_a=vector_a,
        vector_b=vector_b,
        score=_cosine_similarity(vector_a, vector_b),
    )
