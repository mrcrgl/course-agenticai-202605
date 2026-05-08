"""Shared application context and environment-driven factories."""

from __future__ import annotations

import os
from dataclasses import dataclass

from openai import OpenAI
from qdrant_client import QdrantClient

from .jobs import JobFileRepository
from .mcp_config import MCPConfigError, MCPIntegrationConfig, load_mcp_integration_config
from .mcp_tool_port import MCPToolPort
from .paths import jobs_state_dir, mcp_integration_config_file, tasks_state_dir
from .qdrant_ops import DEFAULT_COLLECTION, DEFAULT_EMBEDDING_MODEL
from .rag_ingestion import DEFAULT_RAG_COLLECTION
from .tasks import TaskFileRepository
from .tools_port import BuiltinToolPort, CompositeToolPort, ToolSpec

DEFAULT_MODEL = "gpt-5"
DEFAULT_QDRANT_URL = "http://localhost:7333"


@dataclass(frozen=True)
class ToolRuntimeContext:
    jobs_repository: JobFileRepository
    tasks_repository: TaskFileRepository
    tool_port: CompositeToolPort
    all_tools: list[ToolSpec]


def env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if isinstance(value, str) and value.strip() else default


def env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


def env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError:
        return default
    if minimum is not None and value < minimum:
        return default
    return value


def require_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY. Add it to your .env file.")
    return OpenAI(api_key=api_key)


def qdrant_client_from_env() -> QdrantClient:
    url = env_str("QDRANT_URL", DEFAULT_QDRANT_URL)
    api_key = os.getenv("QDRANT_API_KEY")
    return QdrantClient(url=url, api_key=api_key)


def embedding_model_from_env() -> str:
    return env_str("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def memory_collection_from_env() -> str:
    return env_str("QDRANT_COLLECTION", DEFAULT_COLLECTION)


def rag_collection_from_env() -> str:
    return env_str("QDRANT_RAG_COLLECTION", DEFAULT_RAG_COLLECTION)


def rag_extraction_model_from_env() -> str:
    return env_str("OPENAI_RAG_EXTRACTION_MODEL", env_str("OPENAI_MODEL", DEFAULT_MODEL))


def agent_runtime_poll_interval_from_env() -> float:
    return env_float("AGENT_RUNTIME_POLL_INTERVAL", 2.0, minimum=0.001)


def openai_model_from_env() -> str:
    return env_str("OPENAI_MODEL", DEFAULT_MODEL)


def load_mcp_config_from_default_path() -> MCPIntegrationConfig:
    try:
        return load_mcp_integration_config(mcp_integration_config_file())
    except MCPConfigError as exc:
        raise RuntimeError(f"MCP configuration error: {exc}") from exc


def build_tool_runtime_context(*, mcp_config: MCPIntegrationConfig | None = None) -> ToolRuntimeContext:
    jobs_repository = JobFileRepository(jobs_state_dir())
    tasks_repository = TaskFileRepository(tasks_state_dir())
    builtin_tool_port = BuiltinToolPort(jobs_repository, tasks_repository)
    loaded_mcp_config = mcp_config if mcp_config is not None else load_mcp_config_from_default_path()
    mcp_tool_port = MCPToolPort.from_config(loaded_mcp_config)
    tool_port = CompositeToolPort([builtin_tool_port, mcp_tool_port])
    return ToolRuntimeContext(
        jobs_repository=jobs_repository,
        tasks_repository=tasks_repository,
        tool_port=tool_port,
        all_tools=tool_port.list_tools(),
    )
