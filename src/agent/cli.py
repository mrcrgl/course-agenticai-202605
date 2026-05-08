"""Command-line interface for chat and vector-memory operations."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

from .agent_runtime import AgentRuntime
from .main import run_chat_loop
from .documents_mcp_server import serve_documents_mcp_server
from .jobs import JobFileRepository
from .mcp_config import MCPConfigError, load_mcp_integration_config
from .mcp_tool_port import MCPToolPort
from .memory_files import MemoryFileRepository
from .paths import (
    documents_storage_dir,
    jobs_state_dir,
    mcp_integration_config_file,
    memory_state_dir,
    rag_storage_dir,
    tasks_state_dir,
)
from .qdrant_ops import (
    DEFAULT_COLLECTION,
    DEFAULT_EMBEDDING_MODEL,
    clear_collection,
    ingest_memory_entries,
    pair_similarity,
    similarity_against_baked_strings,
)
from .runtime_processors import EchoProcessor
from .runtime_processors import TaskProcessor
from .tasks import TaskFileRepository
from .tools_port import BuiltinToolPort, CompositeToolPort
from .rag_ingestion import (
    DEFAULT_RAG_COLLECTION,
    FactExtractor,
    extract_chunks,
    ingest_chunks_to_qdrant,
    load_document,
    persist_document,
    read_chunk_file,
    read_metadata_for_chunk_file,
    resolve_chunk_files,
    write_chunk_file,
)

BAKED_FACTS = [
    "Bananas are berries.",
    "Octopuses have three hearts.",
    "Honey never spoils.",
    "Sharks predate trees.",
    "Venus spins backward.",
    "Koalas have fingerprints.",
    "A day on Venus is longer than a year.",
    "Wombat poop is cube-shaped.",
    "Clouds can weigh tons.",
    "Sea otters hold hands while sleeping.",
]


def _require_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY. Add it to your .env file.")
    return OpenAI(api_key=api_key)


def _qdrant_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL", "http://localhost:7333")
    api_key = os.getenv("QDRANT_API_KEY")
    return QdrantClient(url=url, api_key=api_key)


def _embedding_model() -> str:
    return os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def _collection_name() -> str:
    return os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION)


def _rag_collection_name() -> str:
    return os.getenv("QDRANT_RAG_COLLECTION", DEFAULT_RAG_COLLECTION)


def _rag_extraction_model() -> str:
    return os.getenv("OPENAI_RAG_EXTRACTION_MODEL", os.getenv("OPENAI_MODEL", "gpt-5"))


def _rag_ingest_workers() -> int:
    raw = os.getenv("RAG_INGEST_WORKERS", "2").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


def _rag_pdf_fact_workers() -> int:
    raw = os.getenv("RAG_PDF_FACT_WORKERS", "4").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 4


def _positive_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def _rag_embed_batch_size() -> int:
    raw = os.getenv("RAG_EMBED_BATCH_SIZE", "64").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 64


def _agent_runtime_poll_interval() -> float:
    raw = os.getenv("AGENT_RUNTIME_POLL_INTERVAL", "2.0").strip()
    try:
        value = float(raw)
    except ValueError:
        return 2.0
    return value if value > 0 else 2.0


def cmd_chat(_: argparse.Namespace) -> int:
    return run_chat_loop()


def cmd_run_agent_runtime(args: argparse.Namespace) -> int:
    repository = JobFileRepository(jobs_state_dir())
    tasks_repository = TaskFileRepository(tasks_state_dir())
    builtin_tool_port = BuiltinToolPort(repository, tasks_repository)
    try:
        mcp_config = load_mcp_integration_config(mcp_integration_config_file())
    except MCPConfigError as exc:
        raise RuntimeError(f"MCP configuration error: {exc}") from exc
    mcp_tool_port = MCPToolPort.from_config(mcp_config)
    tool_port = CompositeToolPort([builtin_tool_port, mcp_tool_port])
    openai_client = _require_openai_client()
    task_processor = TaskProcessor(
        openai_client=openai_client,
        jobs_repository=repository,
        tasks_repository=tasks_repository,
        tool_port=tool_port,
        tool_specs=tool_port.list_tools(),
    )
    runtime = AgentRuntime(
        repository=repository,
        processors={
            "echo": EchoProcessor(),
            "task_step": task_processor,
        },
    )
    if args.once:
        handled = runtime.run_once()
        print(f"[runtime] completed one cycle, handled_jobs={handled}")
        return 0
    try:
        runtime.run_polling(poll_interval_seconds=float(args.poll_interval))
    except KeyboardInterrupt:
        print("\n[runtime] stopped")
    return 0


def cmd_serve_documents_mcp(args: argparse.Namespace) -> int:
    return serve_documents_mcp_server(
        documents_root=documents_storage_dir(),
        host=args.host,
        port=args.port,
        path=args.path,
    )


def cmd_ingest_memory(_: argparse.Namespace) -> int:
    openai_client = _require_openai_client()
    qdrant_client = _qdrant_client()
    repository = MemoryFileRepository(memory_state_dir())
    entries = repository.list_all_entries()
    if not entries:
        print("No memory entries found in state/memory.")
        return 0

    inserted = ingest_memory_entries(
        openai_client=openai_client,
        qdrant_client=qdrant_client,
        embedding_model=_embedding_model(),
        collection_name=_collection_name(),
        entries=entries,
        source_of_information=os.getenv("MEMORY_SOURCE_OF_INFORMATION", "derived_memory"),
    )
    print(f"Ingested {inserted} memory entries into collection '{_collection_name()}'.")
    return 0


def cmd_clear_vectors(_: argparse.Namespace) -> int:
    qdrant_client = _qdrant_client()
    removed = clear_collection(qdrant_client, _collection_name())
    if removed:
        print(f"Cleared vector collection '{_collection_name()}'.")
    else:
        print(f"Vector collection '{_collection_name()}' does not exist.")
    return 0


def cmd_test_embeddings(args: argparse.Namespace) -> int:
    openai_client = _require_openai_client()
    results = similarity_against_baked_strings(
        openai_client=openai_client,
        embedding_model=_embedding_model(),
        query=args.text,
        baked_strings=BAKED_FACTS,
    )
    print(f"Input: {args.text}")
    print("Cosine similarity against baked random facts:")
    for result in results:
        print(f"- {result.text}: {result.score:.4f}")
    return 0


def cmd_compare_embeddings(_: argparse.Namespace) -> int:
    openai_client = _require_openai_client()
    text_a = input("Text A: ").strip()
    text_b = input("Text B: ").strip()
    if not text_a or not text_b:
        print("Both inputs are required.")
        return 1

    result = pair_similarity(
        openai_client=openai_client,
        embedding_model=_embedding_model(),
        text_a=text_a,
        text_b=text_b,
    )
    print("Vector A:")
    print(result.vector_a)
    print("Vector B:")
    print(result.vector_b)
    print(f"Cosine similarity: {result.score:.6f}")
    return 0


def cmd_ingest_rag_documents(args: argparse.Namespace) -> int:
    source_workers = max(1, int(args.workers))
    pdf_fact_workers = max(1, int(args.pdf_fact_workers))
    storage_root = rag_storage_dir()
    extraction_model = _rag_extraction_model()
    print(
        "[debug] ingest-rag-documents configuration "
        f"sources={len(args.sources)} source_workers={source_workers} "
        f"pdf_fact_workers={pdf_fact_workers} storage={storage_root}"
    )

    def _ingest_one(source: str) -> dict:
        openai_client = _require_openai_client()
        extractor = FactExtractor(openai_client, extraction_model)
        print(f"[debug] source={source} loading")
        loaded = load_document(source)
        print(
            "[debug] source loaded "
            f"kind={loaded.source_kind} media_type={loaded.media_type} bytes={len(loaded.content_bytes)}"
        )
        print(f"[debug] source={source} persisting")
        stored = persist_document(loaded, storage_root)
        print(f"[debug] source={source} extracting chunks")
        chunks = extract_chunks(
            loaded=loaded,
            stored=stored,
            extractor=extractor,
            pdf_fact_workers=pdf_fact_workers,
            progress=lambda msg, _source=source: print(f"[debug] source={_source} {msg}"),
        )
        print(f"[debug] source={source} writing chunk file")
        write_chunk_file(stored, chunks)
        return {
            "source": source,
            "stored": stored,
            "chunks": len(chunks),
        }

    total_chunks = 0
    with ThreadPoolExecutor(max_workers=source_workers) as executor:
        futures = {executor.submit(_ingest_one, source): source for source in args.sources}
        for future in as_completed(futures):
            result = future.result()
            source = result["source"]
            stored = result["stored"]
            chunk_count = result["chunks"]
            total_chunks += chunk_count
            print(f"[debug] source={source} finalized")
            print(
                "Ingested source: "
                f"{source} | hash={stored.file_hash} | chunks={chunk_count}"
            )
            print(f"  stored: {stored.stored_file}")
            print(f"  metadata: {stored.metadata_file}")
            print(f"  chunked: {stored.chunk_file}")

    print(
        f"Completed RAG document ingestion. sources={len(args.sources)} "
        f"chunks={total_chunks}. Run 'embed-rag-chunks' for embedding/upsert."
    )
    return 0


def cmd_embed_rag_chunks(args: argparse.Namespace) -> int:
    openai_client = _require_openai_client()
    qdrant_client = _qdrant_client()
    storage_root = rag_storage_dir()
    embedding_model = _embedding_model()
    rag_collection = _rag_collection_name()
    batch_size = max(1, int(args.batch_size))

    chunk_files = resolve_chunk_files(storage_root, list(args.selectors or []))
    if not chunk_files:
        print(f"No chunk files found in {storage_root}.")
        return 0

    print(
        "[debug] embed-rag-chunks configuration "
        f"chunk_files={len(chunk_files)} batch_size={batch_size} collection={rag_collection}"
    )
    total_chunks = 0
    total_vectors = 0
    for chunk_file in chunk_files:
        print(f"[debug] chunk_file={chunk_file.name} loading")
        chunks = read_chunk_file(chunk_file)
        if not chunks:
            print(f"[debug] chunk_file={chunk_file.name} has no chunks, skipping")
            continue
        metadata = read_metadata_for_chunk_file(chunk_file)
        if not metadata:
            fallback_source = chunks[0].source_uri if chunks else ""
            fallback_hash = chunks[0].file_hash if chunks else ""
            metadata = {
                "hash": fallback_hash,
                "uri": fallback_source,
                "canonical_uri": fallback_source,
                "loaded_at": datetime.now(timezone.utc).isoformat(),
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }
            print(
                f"[debug] chunk_file={chunk_file.name} metadata not found; using inferred fallback metadata"
            )
        print(f"[debug] chunk_file={chunk_file.name} embedding/upserting chunks={len(chunks)}")
        inserted = ingest_chunks_to_qdrant(
            openai_client=openai_client,
            qdrant_client=qdrant_client,
            embedding_model=embedding_model,
            collection_name=rag_collection,
            chunks=chunks,
            metadata=metadata,
            batch_size=batch_size,
            progress=lambda msg, _name=chunk_file.name: print(f"[debug] chunk_file={_name} {msg}"),
        )
        total_chunks += len(chunks)
        total_vectors += inserted
        print(
            f"Embedded chunk file: {chunk_file.name} | chunks={len(chunks)} | vectors={inserted}"
        )

    print(
        "Completed RAG embedding/upsert. "
        f"chunk_files={len(chunk_files)} chunks={total_chunks} vectors={total_vectors} "
        f"collection={rag_collection}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openai-chat",
        description="CLI for chat loop, memory ingestion, and vector operations.",
    )
    subparsers = parser.add_subparsers(dest="command")

    chat_parser = subparsers.add_parser("chat", help="Start the interactive chat loop.")
    chat_parser.set_defaults(handler=cmd_chat)

    runtime_parser = subparsers.add_parser(
        "run-agent-runtime",
        help="Run polling runtime that executes queued jobs with processors.",
    )
    runtime_parser.add_argument(
        "--poll-interval",
        type=float,
        default=_agent_runtime_poll_interval(),
        help="Polling interval in seconds (default: AGENT_RUNTIME_POLL_INTERVAL or 2.0).",
    )
    runtime_parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single polling cycle and exit.",
    )
    runtime_parser.set_defaults(handler=cmd_run_agent_runtime)

    serve_mcp_parser = subparsers.add_parser(
        "serve-documents-mcp",
        help="Run the dedicated HTTP MCP server for document_* tools.",
    )
    serve_mcp_parser.add_argument(
        "--host",
        default=os.getenv("DOCUMENTS_MCP_HOST", "127.0.0.1"),
        help="Host for the documents MCP server (default: DOCUMENTS_MCP_HOST or 127.0.0.1).",
    )
    serve_mcp_parser.add_argument(
        "--port",
        type=_positive_int_arg,
        default=int(os.getenv("DOCUMENTS_MCP_PORT", "7001")),
        help="Port for the documents MCP server (default: DOCUMENTS_MCP_PORT or 7001).",
    )
    serve_mcp_parser.add_argument(
        "--path",
        default=os.getenv("DOCUMENTS_MCP_PATH", "/mcp"),
        help="HTTP path for MCP endpoint (default: DOCUMENTS_MCP_PATH or /mcp).",
    )
    serve_mcp_parser.set_defaults(handler=cmd_serve_documents_mcp)

    ingest_parser = subparsers.add_parser(
        "ingest-memory",
        help="Embed existing state memory and ingest it into Qdrant.",
    )
    ingest_parser.set_defaults(handler=cmd_ingest_memory)

    clear_parser = subparsers.add_parser(
        "clear-vectors",
        help="Clear the configured Qdrant vector collection.",
    )
    clear_parser.set_defaults(handler=cmd_clear_vectors)

    embed_parser = subparsers.add_parser(
        "test-embeddings",
        help="Embed input text and compare cosine similarity to baked random fact strings.",
    )
    embed_parser.add_argument("text", help="Input text to embed and compare.")
    embed_parser.set_defaults(handler=cmd_test_embeddings)

    compare_parser = subparsers.add_parser(
        "compare-embeddings",
        help="Prompt for two texts, print both vectors, and show cosine similarity.",
    )
    compare_parser.set_defaults(handler=cmd_compare_embeddings)

    rag_parser = subparsers.add_parser(
        "ingest-rag-documents",
        help=(
            "Ingest local files and URLs for RAG, store under storage/rag, "
            "and extract chunks."
        ),
    )
    rag_parser.add_argument(
        "sources",
        nargs="+",
        help="Local file paths and/or URLs (supports text, csv, pdf, images).",
    )
    rag_parser.add_argument(
        "--workers",
        type=_positive_int_arg,
        default=_rag_ingest_workers(),
        help=(
            "Number of sources to process in parallel "
            f"(default from RAG_INGEST_WORKERS or {_rag_ingest_workers()})."
        ),
    )
    rag_parser.add_argument(
        "--pdf-fact-workers",
        type=_positive_int_arg,
        default=_rag_pdf_fact_workers(),
        help=(
            "Parallel workers for PDF page visual fact extraction per source "
            f"(default from RAG_PDF_FACT_WORKERS or {_rag_pdf_fact_workers()})."
        ),
    )
    rag_parser.set_defaults(handler=cmd_ingest_rag_documents)

    embed_chunks_parser = subparsers.add_parser(
        "embed-rag-chunks",
        help=(
            "Embed and upsert previously chunked RAG files in batches. "
            "Selectors can be chunk file paths or source hashes."
        ),
    )
    embed_chunks_parser.add_argument(
        "selectors",
        nargs="*",
        help=(
            "Optional chunk file paths or hashes. "
            "If omitted, all chunk files in storage/rag are processed."
        ),
    )
    embed_chunks_parser.add_argument(
        "--batch-size",
        type=_positive_int_arg,
        default=_rag_embed_batch_size(),
        help=(
            "Embedding/upsert batch size "
            f"(default from RAG_EMBED_BATCH_SIZE or {_rag_embed_batch_size()})."
        ),
    )
    embed_chunks_parser.set_defaults(handler=cmd_embed_rag_chunks)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0

    try:
        return int(args.handler(args))
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Command failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
