"""MCP integration configuration loader (HTTP transport)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re

import yaml


class MCPConfigError(Exception):
    """Raised when MCP integration config is malformed."""


@dataclass(frozen=True)
class MCPServerConfig:
    identifier: str
    enabled: bool
    url: str
    tool_prefix: str
    include_tools: list[str]
    exclude_tools: list[str]
    timeout_seconds: float
    protocol_version: str
    auth_headers: dict[str, str]


@dataclass(frozen=True)
class MCPIntegrationConfig:
    servers: list[MCPServerConfig]


_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expect_bool(value: object, field: str, source: Path) -> bool:
    if isinstance(value, bool):
        return value
    raise MCPConfigError(f"{source}: '{field}' must be a boolean")


def _expect_non_empty_str(value: object, field: str, source: Path) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MCPConfigError(f"{source}: '{field}' must be a non-empty string")
    return value.strip()


def _expect_int(value: object, field: str, source: Path, minimum: int) -> int:
    if not isinstance(value, int):
        raise MCPConfigError(f"{source}: '{field}' must be an integer")
    if value < minimum:
        raise MCPConfigError(f"{source}: '{field}' must be >= {minimum}")
    return value


def _expect_float(value: object, field: str, source: Path, minimum: float) -> float:
    if isinstance(value, int):
        value = float(value)
    if not isinstance(value, float):
        raise MCPConfigError(f"{source}: '{field}' must be a number")
    if value < minimum:
        raise MCPConfigError(f"{source}: '{field}' must be >= {minimum}")
    return value


def _expect_str_list(value: object, field: str, source: Path) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise MCPConfigError(f"{source}: '{field}' must be a list")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise MCPConfigError(f"{source}: '{field}' must contain non-empty strings")
        out.append(item.strip())
    return out


def _expect_str_map(value: object, field: str, source: Path) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise MCPConfigError(f"{source}: '{field}' must be an object")
    out: dict[str, str] = {}
    for raw_key, raw_value in value.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise MCPConfigError(f"{source}: '{field}' keys must be non-empty strings")
        if not isinstance(raw_value, str):
            raise MCPConfigError(f"{source}: '{field}' values must be strings")
        out[raw_key.strip()] = _resolve_env_value(raw_value, field, source)
    return out


def _resolve_env_value(raw: str, field: str, source: Path) -> str:
    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_value = match.group(2)
        env_value = os.getenv(var_name)
        if env_value is not None:
            return env_value
        if default_value is not None:
            return default_value
        raise MCPConfigError(
            f"{source}: '{field}' references missing environment variable '{var_name}'"
        )

    return _ENV_VAR_PATTERN.sub(_replace, raw)


def _parse_server(
    identifier: str,
    raw: dict,
    source: Path,
) -> MCPServerConfig:
    enabled_raw = raw.get("enabled", True)
    enabled = enabled_raw if isinstance(enabled_raw, bool) else _expect_bool(enabled_raw, "enabled", source)
    url_raw = raw.get("url")
    if isinstance(url_raw, str) and url_raw.strip():
        url = url_raw.strip()
    else:
        host = _expect_non_empty_str(raw.get("host", "127.0.0.1"), "host", source)
        port = _expect_int(raw.get("port"), "port", source, minimum=1)
        url = f"http://{host}:{port}"
    tool_prefix_raw = raw.get("tool_prefix")
    if tool_prefix_raw is None:
        tool_prefix = f"mcp_{identifier}_"
    else:
        tool_prefix = _expect_non_empty_str(tool_prefix_raw, "tool_prefix", source)
    include_tools = _expect_str_list(raw.get("include_tools", []), "include_tools", source)
    exclude_tools = _expect_str_list(raw.get("exclude_tools", []), "exclude_tools", source)
    timeout_seconds = _expect_float(raw.get("timeout_seconds", 30.0), "timeout_seconds", source, minimum=0.1)
    auth_headers = _expect_str_map(raw.get("auth_headers", {}), "auth_headers", source)
    protocol_version = _expect_non_empty_str(
        raw.get("protocol_version", "2025-06-18"),
        "protocol_version",
        source,
    )
    return MCPServerConfig(
        identifier=identifier,
        enabled=enabled,
        url=url,
        tool_prefix=tool_prefix,
        include_tools=include_tools,
        exclude_tools=exclude_tools,
        timeout_seconds=timeout_seconds,
        protocol_version=protocol_version,
        auth_headers=auth_headers,
    )


def load_mcp_integration_config(path: Path) -> MCPIntegrationConfig:
    if not path.exists():
        return MCPIntegrationConfig(servers=[])
    with path.open("r", encoding="utf-8") as file_obj:
        raw = yaml.safe_load(file_obj) or {}
    if not isinstance(raw, dict):
        raise MCPConfigError(f"{path}: expected top-level object")

    servers_raw = raw.get("servers", {})
    servers: list[MCPServerConfig] = []

    if isinstance(servers_raw, dict):
        for identifier, entry in sorted(servers_raw.items()):
            if not isinstance(identifier, str) or not identifier.strip():
                raise MCPConfigError(f"{path}: server key must be a non-empty string")
            if not isinstance(entry, dict):
                raise MCPConfigError(f"{path}: server '{identifier}' must be an object")
            servers.append(_parse_server(identifier.strip(), entry, path))
    elif isinstance(servers_raw, list):
        for idx, entry in enumerate(servers_raw):
            if not isinstance(entry, dict):
                raise MCPConfigError(f"{path}: servers[{idx}] must be an object")
            identifier = _expect_non_empty_str(entry.get("identifier"), "identifier", path)
            servers.append(_parse_server(identifier, entry, path))
    else:
        raise MCPConfigError(f"{path}: 'servers' must be an object map or list")

    return MCPIntegrationConfig(servers=servers)
