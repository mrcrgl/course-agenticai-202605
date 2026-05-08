"""Chat runtime bootstrap helpers.

This module keeps initialization concerns out of the interactive loop so
`main.py` can focus on command handling and conversation flow.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from .agents import AgentConfigError, AgentDefinition, default_agent_identifier, load_agents
from .app_context import (
    build_tool_runtime_context,
    embedding_model_from_env,
    env_float,
    env_int,
    memory_collection_from_env,
    openai_model_from_env,
    qdrant_client_from_env,
    rag_collection_from_env,
    require_openai_client,
)
from .memory_config import MemoryConfigError, MemoryTypeDefinition, load_memory_types
from .memory_files import MemoryFileRepository
from .memory_runtime import MemoryRuntime
from .paths import agents_config_dir, memory_config_dir, memory_state_dir
from .rag_runtime import ChatRAGRuntime, SimpleReRanker


@dataclass(frozen=True)
class ChatBootstrap:
    state: dict[str, object]


def build_chat_bootstrap() -> ChatBootstrap:
    client = require_openai_client()
    agents = _load_agents_or_raise()
    memory_types = _load_memory_types_or_raise()
    _validate_agent_memory_types(agents, memory_types)

    current_agent_id = _resolve_current_agent_id(agents)
    qdrant_client = qdrant_client_from_env()
    embedding_model = embedding_model_from_env()

    rag_runtime = ChatRAGRuntime(
        client=client,
        qdrant_client=qdrant_client,
        qdrant_collection=rag_collection_from_env(),
        embedding_model=embedding_model,
        reranker=SimpleReRanker(),
        top_k=env_int("RAG_CHAT_TOP_K", 4, minimum=1),
        fetch_k=env_int("RAG_CHAT_FETCH_K", 12, minimum=1),
        score_threshold=env_float("RAG_CHAT_SCORE_THRESHOLD", 0.4),
    )

    memory_runtime = MemoryRuntime(
        client=client,
        memory_types=memory_types,
        repository=MemoryFileRepository(memory_state_dir()),
        qdrant_client=qdrant_client,
        qdrant_collection=memory_collection_from_env(),
        embedding_model=embedding_model,
    )

    tool_context = build_tool_runtime_context()
    state: dict[str, object] = {
        "client": client,
        "model": openai_model_from_env(),
        "extra_system_prompt": os.getenv("OPENAI_SYSTEM_PROMPT", ""),
        "previous_response_id": None,
        "message_history": [],
        "agents": agents,
        "current_agent_id": current_agent_id,
        "memory_runtime": memory_runtime,
        "rag_runtime": rag_runtime,
        "tool_port": tool_context.tool_port,
        "all_tools": tool_context.all_tools,
    }
    return ChatBootstrap(state=state)


def _load_agents_or_raise() -> dict[str, AgentDefinition]:
    try:
        return load_agents(agents_config_dir())
    except AgentConfigError as exc:
        raise RuntimeError(f"Agent configuration error: {exc}") from exc


def _load_memory_types_or_raise() -> dict[str, MemoryTypeDefinition]:
    try:
        return load_memory_types(memory_config_dir())
    except MemoryConfigError as exc:
        raise RuntimeError(f"Memory configuration error: {exc}") from exc


def _validate_agent_memory_types(
    agents: dict[str, AgentDefinition],
    memory_types: dict[str, MemoryTypeDefinition],
) -> None:
    for agent in agents.values():
        for memory_id in agent.memory_types:
            if memory_id in memory_types:
                continue
            raise RuntimeError(
                "Agent configuration error: "
                f"agent '{agent.identifier}' references unknown memory type '{memory_id}'"
            )


def _resolve_current_agent_id(agents: dict[str, AgentDefinition]) -> str:
    requested_agent = os.getenv("OPENAI_AGENT", "").strip()
    if not requested_agent:
        return default_agent_identifier(agents)
    if requested_agent in agents:
        return requested_agent

    print(
        f"OPENAI_AGENT '{requested_agent}' not found, falling back to default.",
        file=sys.stderr,
        flush=True,
    )
    return default_agent_identifier(agents)
