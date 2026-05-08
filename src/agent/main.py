"""Simple streamed CLI chat for OpenAI Responses API."""

from __future__ import annotations

import os
import shlex
import sys
from typing import Optional, cast

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

from .agents import (
    AgentConfigError,
    AgentDefinition,
    build_agent_system_prompt,
    default_agent_identifier,
    load_agents,
)
from .llm_tools import run_turn_with_tools
from .jobs import JobFileRepository
from .mcp_config import MCPConfigError, load_mcp_integration_config
from .mcp_tool_port import MCPToolPort
from .memory_config import MemoryConfigError, load_memory_types
from .memory_files import MemoryFileRepository
from .memory_runtime import ChatMessage, InjectionDebugItem, MemoryRuntime
from .paths import (
    agents_config_dir,
    jobs_state_dir,
    mcp_integration_config_file,
    memory_config_dir,
    memory_state_dir,
    tasks_state_dir,
)
from .qdrant_ops import DEFAULT_COLLECTION, DEFAULT_EMBEDDING_MODEL
from .rag_ingestion import DEFAULT_RAG_COLLECTION
from .rag_runtime import ChatRAGRuntime, RAGDebugItem, SimpleReRanker
from .tools_port import BuiltinToolPort, CompositeToolPort, ToolPort, ToolSpec
from .tasks import TaskFileRepository

DEFAULT_MODEL = "gpt-5"


HELP_TEXT = """Commands:
  /help                 Show this help
  /exit /quit /interrupt Exit the program
  /new                  Start a new chat thread
  /agents               List available agents
  /agent                Show current agent
  /agent <identifier>   Select agent
  /model                Show current model
  /model <name>         Set model
  /tools                List all tools and current agent availability
  /memory               Show injected memory snapshot
  /memory clear         Clear derived memory store
  /system               Show extra system instructions
  /system clear         Clear extra system instructions
  /system <text>        Set extra system instructions
"""

def _current_agent_definition(state: dict[str, object]) -> AgentDefinition:
    agents = cast(dict[str, AgentDefinition], state["agents"])
    current_id = cast(str, state["current_agent_id"])
    return agents[current_id]


def _current_agent_memory_types(state: dict[str, object]) -> list[str]:
    return list(_current_agent_definition(state).memory_types)


def _current_agent_tool_policy(state: dict[str, object]) -> list[str]:
    return list(_current_agent_definition(state).tool_policy)


def _tool_enabled_by_policy(tool_name: str, policy: list[str]) -> bool:
    for pattern in policy:
        if not pattern:
            continue
        normalized = pattern.strip()
        if not normalized:
            continue
        if normalized.endswith("*"):
            prefix = normalized[:-1]
            if prefix and tool_name.startswith(prefix):
                return True
        if tool_name == normalized or tool_name.startswith(normalized):
            return True
    return False


def _enabled_tool_specs(state: dict[str, object]) -> list[ToolSpec]:
    all_tools = cast(list[ToolSpec], state["all_tools"])
    policy = _current_agent_tool_policy(state)
    return [tool for tool in all_tools if _tool_enabled_by_policy(tool.name, policy)]


def _build_system_prompt(
    state: dict[str, object],
    user_message: str,
) -> tuple[str, list[InjectionDebugItem], list[RAGDebugItem]]:
    agent_prompt = build_agent_system_prompt(_current_agent_definition(state))
    memory_runtime = cast(MemoryRuntime, state["memory_runtime"])
    rag_runtime = cast(ChatRAGRuntime, state["rag_runtime"])
    current_agent_id = cast(str, state["current_agent_id"])
    memory_prompt, debug_items = memory_runtime.render_injection_block(
        current_agent_id,
        _current_agent_memory_types(state),
        user_message=user_message,
    )
    rag_prompt, rag_debug_items = rag_runtime.render_injection_block(user_message)
    extra = cast(str, state["extra_system_prompt"]).strip()
    sections = [agent_prompt]
    if memory_prompt:
        sections.append(memory_prompt)
    if rag_prompt:
        sections.append(rag_prompt)
    if extra:
        sections.append(f"Additional instructions:\n{extra}")
    return "\n\n".join(sections), debug_items, rag_debug_items


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(1, value)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        return float(raw)
    except ValueError:
        return default


def _print_agent(agent: AgentDefinition, is_current: bool = False) -> None:
    marker = "*" if is_current else " "
    print(f"{marker} {agent.identifier}")
    print(f"  role: {agent.role}")
    print(f"  behavior: {agent.behavior}")
    print("  capabilities:")
    for capability in agent.capabilities:
        print(f"    - {capability}")
    print(f"  memory_types: {', '.join(agent.memory_types) if agent.memory_types else '(none)'}")
    print(f"  tool_policy: {', '.join(agent.tool_policy) if agent.tool_policy else '(none)'}")


def _list_agents(state: dict[str, object]) -> None:
    agents = cast(dict[str, AgentDefinition], state["agents"])
    current_id = cast(str, state["current_agent_id"])
    print("Available agents:")
    for identifier in sorted(agents):
        _print_agent(agents[identifier], is_current=(identifier == current_id))


def _list_tools(state: dict[str, object]) -> None:
    all_tools = cast(list[ToolSpec], state["all_tools"])
    policy = _current_agent_tool_policy(state)
    current_agent_id = cast(str, state["current_agent_id"])
    print(f"Tools for agent '{current_agent_id}':")
    for tool in all_tools:
        marker = "*" if _tool_enabled_by_policy(tool.name, policy) else " "
        print(f"{marker} {tool.name} - {tool.description}")


def handle_command(command_line: str, state: dict[str, object]) -> bool:
    """Handle a slash command.

    Returns False when the app should exit.
    """
    try:
        parts = shlex.split(command_line)
    except ValueError as exc:
        print(f"Invalid command syntax: {exc}")
        return True

    if not parts:
        return True

    command = parts[0].lower()
    args = parts[1:]

    if command in {"/exit", "/quit", "/interrupt"}:
        return False

    if command == "/help":
        print(HELP_TEXT)
        return True

    if command == "/new":
        state["previous_response_id"] = None
        cast(list[ChatMessage], state["message_history"]).clear()
        print("Started a new chat thread.")
        return True

    if command == "/agents":
        _list_agents(state)
        return True

    if command == "/agent":
        agents = cast(dict[str, AgentDefinition], state["agents"])
        current_id = cast(str, state["current_agent_id"])
        if not args:
            print("Current agent:")
            _print_agent(agents[current_id], is_current=True)
            return True

        selected = args[0]
        if selected not in agents:
            print(f"Unknown agent '{selected}'. Use /agents.")
            return True

        if selected == current_id:
            print(f"Agent already selected: {selected}")
            return True

        state["current_agent_id"] = selected
        state["previous_response_id"] = None
        cast(list[ChatMessage], state["message_history"]).clear()
        print(f"Switched to agent: {selected}")
        print("Conversation thread reset for the new agent context.")
        return True

    if command == "/model":
        if args:
            state["model"] = args[0]
            print(f"Model set to: {state['model']}")
        else:
            print(f"Current model: {state['model']}")
        return True

    if command == "/tools":
        _list_tools(state)
        return True

    if command == "/memory":
        memory_runtime = cast(MemoryRuntime, state["memory_runtime"])
        current_agent_id = cast(str, state["current_agent_id"])
        allowed_memory_ids = _current_agent_memory_types(state)
        if len(args) == 1 and args[0].lower() == "clear":
            removed = memory_runtime.clear_memory(current_agent_id)
            print(f"Derived memory cleared for agent '{current_agent_id}' ({removed} files removed).")
            return True
        snapshot, _ = memory_runtime.render_injection_block(
            current_agent_id,
            allowed_memory_ids,
        )
        print(snapshot or "No memory available yet.")
        return True

    if command == "/system":
        if not args:
            current = cast(str, state["extra_system_prompt"]) or "(empty)"
            print(f"Current extra system instructions: {current}")
            return True

        if len(args) == 1 and args[0].lower() == "clear":
            state["extra_system_prompt"] = ""
            print("Extra system instructions cleared.")
            return True

        state["extra_system_prompt"] = " ".join(args)
        print("Extra system instructions updated.")
        return True

    print("Unknown command. Use /help.")
    return True


def run_chat_loop() -> int:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Missing OPENAI_API_KEY. Add it to your .env file.", file=sys.stderr)
        return 1

    try:
        agents = load_agents(agents_config_dir())
    except AgentConfigError as exc:
        print(f"Agent configuration error: {exc}", file=sys.stderr)
        return 1
    try:
        memory_types = load_memory_types(memory_config_dir())
    except MemoryConfigError as exc:
        print(f"Memory configuration error: {exc}", file=sys.stderr)
        return 1
    try:
        mcp_config = load_mcp_integration_config(mcp_integration_config_file())
    except MCPConfigError as exc:
        print(f"MCP configuration error: {exc}", file=sys.stderr)
        return 1
    for agent in agents.values():
        for memory_id in agent.memory_types:
            if memory_id not in memory_types:
                print(
                    (
                        f"Agent configuration error: agent '{agent.identifier}' references "
                        f"unknown memory type '{memory_id}'"
                    ),
                    file=sys.stderr,
                )
                return 1

    requested_agent = os.getenv("OPENAI_AGENT", "").strip()
    if requested_agent and requested_agent in agents:
        current_agent_id = requested_agent
    elif requested_agent and requested_agent not in agents:
        print(
            f"OPENAI_AGENT '{requested_agent}' not found, falling back to default.",
            file=sys.stderr,
        )
        current_agent_id = default_agent_identifier(agents)
    else:
        current_agent_id = default_agent_identifier(agents)

    client = OpenAI(api_key=api_key)
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:7333")
    qdrant_api_key = os.getenv("QDRANT_API_KEY") or None
    qdrant_collection = os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION)
    qdrant_rag_collection = os.getenv("QDRANT_RAG_COLLECTION", DEFAULT_RAG_COLLECTION)
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    rag_runtime = ChatRAGRuntime(
        client=client,
        qdrant_client=qdrant_client,
        qdrant_collection=qdrant_rag_collection,
        embedding_model=embedding_model,
        reranker=SimpleReRanker(),
        top_k=_env_int("RAG_CHAT_TOP_K", 4),
        fetch_k=_env_int("RAG_CHAT_FETCH_K", 12),
        score_threshold=_env_float("RAG_CHAT_SCORE_THRESHOLD", 0.4),
    )
    jobs_repository = JobFileRepository(jobs_state_dir())
    tasks_repository = TaskFileRepository(tasks_state_dir())
    builtin_tool_port = BuiltinToolPort(jobs_repository, tasks_repository)
    mcp_tool_port = MCPToolPort.from_config(mcp_config)
    tool_port: ToolPort = CompositeToolPort([builtin_tool_port, mcp_tool_port])
    all_tools = tool_port.list_tools()
    memory_repository = MemoryFileRepository(memory_state_dir())
    memory_runtime = MemoryRuntime(
        client=client,
        memory_types=memory_types,
        repository=memory_repository,
        qdrant_client=qdrant_client,
        qdrant_collection=qdrant_collection,
        embedding_model=embedding_model,
    )

    state: dict[str, object] = {
        "model": os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
        "extra_system_prompt": os.getenv("OPENAI_SYSTEM_PROMPT", ""),
        "previous_response_id": None,
        "message_history": [],
        "agents": agents,
        "current_agent_id": current_agent_id,
        "memory_runtime": memory_runtime,
        "rag_runtime": rag_runtime,
        "tool_port": tool_port,
        "all_tools": all_tools,
    }

    print("OpenAI Chat CLI")
    print(f"Current agent: {current_agent_id}")
    print("Type /help for commands. Press Ctrl+C during generation to stop a response.")

    while True:
        try:
            user_text = input("\nYou> ").strip()
        except EOFError:
            print("\nBye.")
            break
        except KeyboardInterrupt:
            print("\nBye.")
            break

        if not user_text:
            continue

        if user_text.startswith("/"):
            should_continue = handle_command(user_text, state)
            if not should_continue:
                print("Bye.")
                break
            continue

        try:
            system_prompt, debug_items, rag_debug_items = _build_system_prompt(state, user_text)
            if debug_items:
                print("[debug] injected memory:")
                for item in debug_items:
                    short_text = item.text if len(item.text) <= 80 else f"{item.text[:77]}..."
                    print(
                        f"[debug] {item.memory_type}/{item.strategy} score={item.score:.2f} {short_text}"
                    )
            else:
                print("[debug] injected memory: none")
            if rag_debug_items:
                print("[debug] injected rag:")
                for item in rag_debug_items:
                    short_text = item.text if len(item.text) <= 80 else f"{item.text[:77]}..."
                    print(
                        "[debug] "
                        f"rank={item.rank} source={item.source} "
                        f"final={item.final_score:.2f} "
                        f"vector={item.vector_score:.2f} lexical={item.lexical_score:.2f} "
                        f"{short_text}"
                    )
            else:
                print("[debug] injected rag: none")

            turn = run_turn_with_tools(
                client=client,
                model=str(state["model"]),
                user_text=user_text,
                previous_response_id=cast(Optional[str], state["previous_response_id"]),
                system_prompt=system_prompt,
                tool_port=cast(ToolPort, state["tool_port"]),
                enabled_tool_specs=_enabled_tool_specs(state),
            )
            print(f"Assistant> {turn.assistant_text}")

            response_id = turn.response_id
            if response_id:
                state["previous_response_id"] = response_id

            history = cast(list[ChatMessage], state["message_history"])
            history.append(ChatMessage(role="user", content=user_text))
            history.append(ChatMessage(role="assistant", content=turn.assistant_text))
            cast(MemoryRuntime, state["memory_runtime"]).submit_derivation(
                cast(str, state["current_agent_id"]),
                history,
                _current_agent_memory_types(state),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"\nRequest failed: {exc}")

    cast(MemoryRuntime, state["memory_runtime"]).shutdown()
    return 0


def main() -> int:
    return run_chat_loop()


if __name__ == "__main__":
    raise SystemExit(main())
