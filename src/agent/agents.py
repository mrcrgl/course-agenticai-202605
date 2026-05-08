"""Agent configuration loader and system-prompt builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .paths import agents_config_dir


class AgentConfigError(Exception):
    """Raised when agent configuration is missing or invalid."""


@dataclass(frozen=True)
class AgentDefinition:
    identifier: str
    role: str
    behavior: str
    capabilities: list[str]
    memory_types: list[str]
    tool_policy: list[str]


def _expect_string(data: dict, key: str, source: Path) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise AgentConfigError(f"{source}: '{key}' must be a non-empty string")
    return value.strip()


def _expect_capabilities(data: dict, source: Path) -> list[str]:
    value = data.get("capabilities")
    if not isinstance(value, list) or not value:
        raise AgentConfigError(f"{source}: 'capabilities' must be a non-empty list")

    capabilities: list[str] = []
    for capability in value:
        if not isinstance(capability, str) or not capability.strip():
            raise AgentConfigError(f"{source}: capabilities must contain non-empty strings")
        capabilities.append(capability.strip())
    return capabilities


def _expect_string_list(
    data: dict,
    key: str,
    source: Path,
    allow_empty: bool,
) -> list[str]:
    value = data.get(key)
    if not isinstance(value, list):
        raise AgentConfigError(f"{source}: '{key}' must be a list")

    items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise AgentConfigError(f"{source}: '{key}' must contain non-empty strings")
        items.append(item.strip())

    if not allow_empty and not items:
        raise AgentConfigError(f"{source}: '{key}' must be a non-empty list")
    return items


def load_agent(path: Path) -> AgentDefinition:
    with path.open("r", encoding="utf-8") as file_obj:
        raw = yaml.safe_load(file_obj) or {}

    if not isinstance(raw, dict):
        raise AgentConfigError(f"{path}: expected top-level object")

    return AgentDefinition(
        identifier=_expect_string(raw, "identifier", path),
        role=_expect_string(raw, "role", path),
        behavior=_expect_string(raw, "behavior", path),
        capabilities=_expect_capabilities(raw, path),
        memory_types=_expect_string_list(raw, "memory_types", path, allow_empty=True),
        tool_policy=_expect_string_list(raw, "tool_policy", path, allow_empty=True),
    )


def load_agents(config_dir: Path) -> dict[str, AgentDefinition]:
    if not config_dir.exists():
        raise AgentConfigError(f"Missing directory: {config_dir}")

    loaded: dict[str, AgentDefinition] = {}
    for path in sorted(config_dir.glob("*.yaml")):
        agent = load_agent(path)
        if agent.identifier in loaded:
            raise AgentConfigError(f"Duplicate agent identifier: {agent.identifier}")
        loaded[agent.identifier] = agent

    if not loaded:
        raise AgentConfigError(f"No agent configs found in: {config_dir}")

    return loaded


def default_agent_identifier(agents: dict[str, AgentDefinition]) -> str:
    return sorted(agents.keys())[0]


def build_agent_system_prompt(agent: AgentDefinition) -> str:
    capabilities = "\n".join(f"- {item}" for item in agent.capabilities)
    return (
        "You are an assistant operating under a strict agent profile.\n"
        "Only fulfill requests that are in-scope for the role, behavior, and capabilities below.\n"
        "If a request is out-of-scope, refuse it and explain briefly.\n\n"
        f"Agent Identifier: {agent.identifier}\n"
        f"Role: {agent.role}\n"
        f"Behavior: {agent.behavior}\n"
        "Capabilities:\n"
        f"{capabilities}"
    )
