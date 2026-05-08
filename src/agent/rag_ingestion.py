"""Document ingestion pipeline for RAG storage and vector indexing."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import mimetypes
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse
from uuid import uuid4

import fitz
import requests
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from .qdrant_ops import embed_texts, ensure_collection
from .rag_chunking import chunk_text, split_paragraphs


DEFAULT_RAG_COLLECTION = "rag_documents"
ProgressFn = Callable[[str], None]


@dataclass(frozen=True)
class LoadedDocument:
    uri: str
    canonical_uri: str
    loaded_at: str
    content_bytes: bytes
    media_type: str
    source_kind: str


@dataclass(frozen=True)
class StoredDocument:
    file_hash: str
    stored_file: Path
    metadata_file: Path
    chunk_file: Path
    metadata: dict


@dataclass(frozen=True)
class ExtractedChunk:
    text: str
    file: str
    file_hash: str
    page: int | None
    paragraph: int | None
    media_type: str
    source_uri: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _guess_media_type(uri: str, fallback: str = "application/octet-stream") -> str:
    guessed, _ = mimetypes.guess_type(uri)
    return guessed or fallback


def _hash_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _extension_from_media_type(media_type: str) -> str:
    normalized = media_type.strip().lower()
    if not normalized:
        return "bin"

    overrides = {
        "image/jpeg": "jpg",
        "image/jpg": "jpg",
        "text/plain": "txt",
        "application/octet-stream": "bin",
    }
    if normalized in overrides:
        return overrides[normalized]

    guessed = mimetypes.guess_extension(normalized, strict=False)
    if not guessed:
        return "bin"
    ext = guessed.lstrip(".").lower()
    if not ext:
        return "bin"
    if ext == "jpe":
        return "jpg"
    return ext


def load_document(uri_or_path: str) -> LoadedDocument:
    loaded_at = _now_iso()
    parsed = urlparse(uri_or_path)
    if parsed.scheme in {"http", "https"}:
        response = requests.get(uri_or_path, timeout=30)
        response.raise_for_status()
        media_type = response.headers.get("content-type", "").split(";")[0].strip()
        if not media_type:
            media_type = _guess_media_type(uri_or_path)
        return LoadedDocument(
            uri=uri_or_path,
            canonical_uri=str(response.url),
            loaded_at=loaded_at,
            content_bytes=response.content,
            media_type=media_type,
            source_kind="url",
        )

    path = Path(uri_or_path).expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {uri_or_path}")
    content = path.read_bytes()
    return LoadedDocument(
        uri=uri_or_path,
        canonical_uri=str(path),
        loaded_at=loaded_at,
        content_bytes=content,
        media_type=_guess_media_type(path.name),
        source_kind="file",
    )


def persist_document(loaded: LoadedDocument, storage_root: Path) -> StoredDocument:
    storage_root.mkdir(parents=True, exist_ok=True)
    file_hash = _hash_bytes(loaded.content_bytes)
    file_ext = _extension_from_media_type(loaded.media_type)
    stored_file = storage_root / f"{file_hash}.{file_ext}"
    metadata_file = storage_root / f"{file_hash}_metadata.json"
    chunk_file = storage_root / f"{file_hash}_chunked.json"

    if not stored_file.exists():
        stored_file.write_bytes(loaded.content_bytes)

    metadata = {
        "hash": file_hash,
        "uri": loaded.uri,
        "canonical_uri": loaded.canonical_uri,
        "source_kind": loaded.source_kind,
        "media_type": loaded.media_type,
        "stored_ext": file_ext,
        "size_bytes": len(loaded.content_bytes),
        "loaded_at": loaded.loaded_at,
        "ingested_at": _now_iso(),
        "stored_file": str(stored_file),
    }
    metadata_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return StoredDocument(
        file_hash=file_hash,
        stored_file=stored_file,
        metadata_file=metadata_file,
        chunk_file=chunk_file,
        metadata=metadata,
    )


class FactExtractor:
    """LLM-based fact extraction for images and table-like content."""

    def __init__(self, client: OpenAI, model: str) -> None:
        self._client = client
        self._model = model

    def extract_from_image(self, image_bytes: bytes, *, context: str) -> list[str]:
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        image_url = f"data:image/png;base64,{image_b64}"
        prompt = (
            "Extract concise factual statements from this visual content. "
            "Focus on tables, charts, and images. Return one fact per line. "
            "If no useful facts exist, return empty output.\n"
            f"Context: {context}"
        )
        response = self._client.responses.create(
            model=self._model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": image_url},
                    ],
                }
            ],
        )
        return _lines(response.output_text or "")

    def extract_from_table_text(self, table_text: str, *, context: str) -> list[str]:
        prompt = (
            "Extract concise factual statements from this table-like content. "
            "Return one fact per line. If no useful facts exist, return empty output.\n"
            f"Context: {context}\n\n"
            f"Content:\n{table_text}"
        )
        response = self._client.responses.create(model=self._model, input=prompt)
        return _lines(response.output_text or "")


def _lines(text: str) -> list[str]:
    items: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("- "):
            line = line[2:].strip()
        if line:
            items.append(line)
    return items


def _extract_text_chunks(
    *,
    file_hash: str,
    source_uri: str,
    text: str,
    media_type: str = "text",
) -> list[ExtractedChunk]:
    chunks: list[ExtractedChunk] = []
    paragraphs = split_paragraphs(text)
    paragraph_index = 0
    for paragraph in paragraphs:
        for piece in chunk_text(paragraph):
            chunks.append(
                ExtractedChunk(
                    text=piece,
                    file=file_hash,
                    file_hash=file_hash,
                    page=None,
                    paragraph=paragraph_index,
                    media_type=media_type,
                    source_uri=source_uri,
                )
            )
        paragraph_index += 1
    return chunks


def extract_chunks(
    *,
    loaded: LoadedDocument,
    stored: StoredDocument,
    extractor: FactExtractor,
    pdf_fact_workers: int = 1,
    progress: Optional[ProgressFn] = None,
) -> list[ExtractedChunk]:
    media_type = loaded.media_type.lower()
    if media_type.startswith("text/"):
        if progress:
            progress("extracting text chunks")
        text = loaded.content_bytes.decode("utf-8", errors="ignore")
        return _extract_text_chunks(
            file_hash=stored.file_hash,
            source_uri=loaded.canonical_uri,
            text=text,
        )

    if media_type in {"text/csv", "application/csv"} or loaded.uri.lower().endswith(".csv"):
        if progress:
            progress("extracting csv rows and table facts")
        text = loaded.content_bytes.decode("utf-8", errors="ignore")
        rows = list(csv.reader(StringIO(text)))
        row_lines = [" | ".join(cell.strip() for cell in row) for row in rows if row]
        base_chunks = _extract_text_chunks(
            file_hash=stored.file_hash,
            source_uri=loaded.canonical_uri,
            text="\n\n".join(row_lines),
            media_type="table",
        )
        facts = extractor.extract_from_table_text(
            "\n".join(row_lines),
            context=loaded.canonical_uri,
        )
        for idx, fact in enumerate(facts):
            base_chunks.append(
                ExtractedChunk(
                    text=fact,
                    file=stored.file_hash,
                    file_hash=stored.file_hash,
                    page=None,
                    paragraph=idx,
                    media_type="table_fact",
                    source_uri=loaded.canonical_uri,
                )
            )
        return base_chunks

    if media_type == "application/pdf" or loaded.uri.lower().endswith(".pdf"):
        if progress:
            progress("extracting pdf content")
        return _extract_pdf_chunks(
            loaded=loaded,
            stored=stored,
            extractor=extractor,
            pdf_fact_workers=pdf_fact_workers,
            progress=progress,
        )

    if media_type.startswith("image/"):
        if progress:
            progress("extracting image facts")
        facts = extractor.extract_from_image(loaded.content_bytes, context=loaded.canonical_uri)
        return [
            ExtractedChunk(
                text=fact,
                file=stored.file_hash,
                file_hash=stored.file_hash,
                page=None,
                paragraph=idx,
                media_type="image",
                source_uri=loaded.canonical_uri,
            )
            for idx, fact in enumerate(facts)
        ]

    raise ValueError(f"Unsupported media type: {loaded.media_type}")


def _extract_pdf_chunks(
    *,
    loaded: LoadedDocument,
    stored: StoredDocument,
    extractor: FactExtractor,
    pdf_fact_workers: int = 1,
    progress: Optional[ProgressFn] = None,
) -> list[ExtractedChunk]:
    doc = fitz.open(stream=loaded.content_bytes, filetype="pdf")
    chunks: list[ExtractedChunk] = []
    total_pages = len(doc)
    worker_count = max(1, pdf_fact_workers)
    if worker_count == 1:
        for page_index in range(len(doc)):
            page = doc[page_index]
            page_number = page_index + 1
            if progress:
                progress(f"pdf page {page_number}/{total_pages}: text extraction")

            page_text = page.get_text("text")
            paragraphs = split_paragraphs(page_text)
            paragraph_index = 0
            for paragraph in paragraphs:
                for piece in chunk_text(paragraph):
                    chunks.append(
                        ExtractedChunk(
                            text=piece,
                            file=stored.file_hash,
                            file_hash=stored.file_hash,
                            page=page_number,
                            paragraph=paragraph_index,
                            media_type="text",
                            source_uri=loaded.canonical_uri,
                        )
                    )
                paragraph_index += 1

            if progress:
                progress(f"pdf page {page_number}/{total_pages}: visual fact extraction")
            pix = page.get_pixmap(dpi=160)
            image_bytes = pix.tobytes("png")
            image_facts = extractor.extract_from_image(
                image_bytes,
                context=f"{loaded.canonical_uri} page {page_number}",
            )
            for fact_index, fact in enumerate(image_facts):
                chunks.append(
                    ExtractedChunk(
                        text=fact,
                        file=stored.file_hash,
                        file_hash=stored.file_hash,
                        page=page_number,
                        paragraph=fact_index,
                        media_type="image",
                        source_uri=loaded.canonical_uri,
                    )
                )
        return chunks

    page_futures: dict[Future[list[str]], int] = {}
    page_facts: dict[int, list[str]] = {}
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for page_index in range(len(doc)):
            page = doc[page_index]
            page_number = page_index + 1
            if progress:
                progress(f"pdf page {page_number}/{total_pages}: text extraction")

            page_text = page.get_text("text")
            paragraphs = split_paragraphs(page_text)
            paragraph_index = 0
            for paragraph in paragraphs:
                for piece in chunk_text(paragraph):
                    chunks.append(
                        ExtractedChunk(
                            text=piece,
                            file=stored.file_hash,
                            file_hash=stored.file_hash,
                            page=page_number,
                            paragraph=paragraph_index,
                            media_type="text",
                            source_uri=loaded.canonical_uri,
                        )
                    )
                paragraph_index += 1

            if progress:
                progress(f"pdf page {page_number}/{total_pages}: visual fact extraction queued")
            pix = page.get_pixmap(dpi=160)
            image_bytes = pix.tobytes("png")
            future = executor.submit(
                extractor.extract_from_image,
                image_bytes,
                context=f"{loaded.canonical_uri} page {page_number}",
            )
            page_futures[future] = page_number

        for future in as_completed(page_futures):
            page_number = page_futures[future]
            image_facts = future.result()
            page_facts[page_number] = image_facts
            if progress:
                progress(
                    f"pdf page {page_number}/{total_pages}: visual fact extraction done facts={len(image_facts)}"
                )

    for page_number in range(1, total_pages + 1):
        for fact_index, fact in enumerate(page_facts.get(page_number, [])):
            chunks.append(
                ExtractedChunk(
                    text=fact,
                    file=stored.file_hash,
                    file_hash=stored.file_hash,
                    page=page_number,
                    paragraph=fact_index,
                    media_type="image",
                    source_uri=loaded.canonical_uri,
                )
            )

    return chunks


def write_chunk_file(stored: StoredDocument, chunks: list[ExtractedChunk]) -> None:
    payload = [asdict(chunk) for chunk in chunks]
    stored.chunk_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_chunk_file(chunk_file: Path) -> list[ExtractedChunk]:
    raw = json.loads(chunk_file.read_text(encoding="utf-8"))
    chunks: list[ExtractedChunk] = []
    for item in raw:
        chunks.append(
            ExtractedChunk(
                text=str(item.get("text", "")),
                file=str(item.get("file", "")),
                file_hash=str(item.get("file_hash", item.get("file", ""))),
                page=item.get("page"),
                paragraph=item.get("paragraph"),
                media_type=str(item.get("media_type", "text")),
                source_uri=str(item.get("source_uri", "")),
            )
        )
    return chunks


def _metadata_candidates_for_chunk_file(chunk_file: Path) -> list[Path]:
    name = chunk_file.name
    candidates: list[Path] = []
    if name.endswith("_chunked.json"):
        base = name[: -len("_chunked.json")]
        candidates.append(chunk_file.with_name(f"{base}_metadata.json"))
    if name.startswith("_chunked_") and name.endswith(".json"):
        base = name[len("_chunked_") : -len(".json")]
        candidates.append(chunk_file.with_name(f"{base}_metadata.json"))
        candidates.append(chunk_file.with_name(f"_metadata_{base}.json"))
    return candidates


def read_metadata_for_chunk_file(chunk_file: Path) -> dict:
    for candidate in _metadata_candidates_for_chunk_file(chunk_file):
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


def resolve_chunk_files(storage_root: Path, selectors: list[str]) -> list[Path]:
    selected: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path) -> None:
        resolved = str(path.resolve())
        if resolved in seen:
            return
        seen.add(resolved)
        selected.append(path.resolve())

    if not selectors:
        for path in sorted(storage_root.glob("*_chunked.json")):
            _add(path)
        for path in sorted(storage_root.glob("_chunked_*.json")):
            _add(path)
        return selected

    for raw in selectors:
        path = Path(raw).expanduser()
        if path.exists() and path.is_file():
            _add(path)
            continue

        hash_id = raw.strip()
        candidates = [
            storage_root / f"{hash_id}_chunked.json",
            storage_root / f"_chunked_{hash_id}.json",
        ]
        matched = False
        for candidate in candidates:
            if candidate.exists():
                _add(candidate)
                matched = True
        if not matched:
            raise FileNotFoundError(
                f"No chunk file found for selector '{raw}'. "
                "Expected a chunk file path or a known hash in storage/rag."
            )

    return selected


def ingest_chunks_to_qdrant(
    *,
    openai_client: OpenAI,
    qdrant_client: QdrantClient,
    embedding_model: str,
    collection_name: str,
    chunks: list[ExtractedChunk],
    metadata: dict,
    batch_size: int = 64,
    progress: Optional[ProgressFn] = None,
) -> int:
    if not chunks:
        return 0
    effective_batch_size = max(1, int(batch_size))
    ingested_at = metadata.get("ingested_at", _now_iso())
    loaded_at = metadata.get("loaded_at", _now_iso())
    uri = metadata.get("uri", "")
    canonical_uri = metadata.get("canonical_uri", uri)
    file_hash = metadata.get("hash", "")
    inserted = 0
    total = len(chunks)
    for start in range(0, total, effective_batch_size):
        end = min(start + effective_batch_size, total)
        batch_chunks = chunks[start:end]
        batch_index = (start // effective_batch_size) + 1
        total_batches = (total + effective_batch_size - 1) // effective_batch_size
        filtered_chunks = [chunk for chunk in batch_chunks if chunk.text.strip()]
        if not filtered_chunks:
            if progress:
                progress(
                    f"skipping batch {batch_index}/{total_batches}: all chunk texts empty"
                )
            continue
        texts = [chunk.text for chunk in filtered_chunks]
        try:
            vectors = embed_texts(openai_client, embedding_model, texts)
            ensure_collection(qdrant_client, collection_name, len(vectors[0]))

            points: list[PointStruct] = []
            for chunk, vector in zip(filtered_chunks, vectors):
                payload = {
                    "text": chunk.text,
                    "uri": canonical_uri,
                    "input_uri": uri,
                    "source_uri": chunk.source_uri,
                    "file_hash": file_hash,
                    "file": chunk.file,
                    "page": chunk.page,
                    "paragraph": chunk.paragraph,
                    "media_type": chunk.media_type,
                    "loaded_at": loaded_at,
                    "ingested_at": ingested_at,
                    "source_of_information": "document_rag_ingest",
                }
                points.append(PointStruct(id=str(uuid4()), vector=vector, payload=payload))

            qdrant_client.upsert(collection_name=collection_name, points=points)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Embedding/upsert batch {batch_index}/{total_batches} failed "
                f"(start={start}, end={end}, size={len(filtered_chunks)}): {exc}"
            ) from exc

        inserted += len(points)
        if progress:
            progress(
                f"embedded/upserted batch {batch_index}/{total_batches} "
                f"size={len(points)} inserted_total={inserted}/{total}"
            )
    return inserted
