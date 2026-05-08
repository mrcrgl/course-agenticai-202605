"""Memory strategy configuration loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from .paths import memory_config_dir


class MemoryConfigError(Exception):
    """Raised when memory configuration is missing or invalid."""


@dataclass(frozen=True)
class DerivationStrategy:
    model: str
    max_messages: int
    score_threshold: float
    inject_previous_memory: bool
    previous_memory_last_n: int
    prompt: str


@dataclass(frozen=True)
class InjectionStrategy:
    strategy: str
    token_budget: int
    last_n: Optional[int]
    top_k: Optional[int]


@dataclass(frozen=True)
class MemoryTypeDefinition:
    identifier: str
    derivation: DerivationStrategy
    injection: InjectionStrategy


def _expect_non_empty_string(data: dict, key: str, source: Path) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise MemoryConfigError(f"{source}: '{key}' must be a non-empty string")
    return value.strip()


def _expect_positive_int(data: dict, key: str, source: Path) -> int:
    value = data.get(key)
    if not isinstance(value, int) or value <= 0:
        raise MemoryConfigError(f"{source}: '{key}' must be a positive integer")
    return value


def _expect_score_threshold(data: dict, key: str, source: Path) -> float:
    value = data.get(key)
    if isinstance(value, int):
        value = float(value)
    if not isinstance(value, float):
        raise MemoryConfigError(f"{source}: '{key}' must be a float between 0.0 and 1.0")
    if value < 0.0 or value > 1.0:
        raise MemoryConfigError(f"{source}: '{key}' must be between 0.0 and 1.0")
    return value


def _expect_bool(data: dict, key: str, source: Path) -> bool:
    value = data.get(key)
    if not isinstance(value, bool):
        raise MemoryConfigError(f"{source}: '{key}' must be a boolean")
    return value


def _load_derivation(data: dict, source: Path) -> DerivationStrategy:
    value = data.get("derivation")
    if not isinstance(value, dict):
        raise MemoryConfigError(f"{source}: 'derivation' must be an object")

    return DerivationStrategy(
        model=_expect_non_empty_string(value, "model", source),
        max_messages=_expect_positive_int(value, "max_messages", source),
        score_threshold=_expect_score_threshold(value, "score_threshold", source),
        inject_previous_memory=_expect_bool(value, "inject_previous_memory", source),
        previous_memory_last_n=_expect_positive_int(value, "previous_memory_last_n", source),
        prompt=_expect_non_empty_string(value, "prompt", source),
    )


def _load_injection(data: dict, source: Path) -> InjectionStrategy:
    value = data.get("injection")
    if not isinstance(value, dict):
        raise MemoryConfigError(f"{source}: 'injection' must be an object")

    strategy = _expect_non_empty_string(value, "strategy", source)
    if strategy not in {"last_n", "rag"}:
        raise MemoryConfigError(f"{source}: unsupported injection strategy '{strategy}'")
    token_budget = _expect_positive_int(value, "token_budget", source)
    if strategy == "last_n":
        return InjectionStrategy(
            strategy=strategy,
            token_budget=token_budget,
            last_n=_expect_positive_int(value, "last_n", source),
            top_k=None,
        )

    return InjectionStrategy(
        strategy=strategy,
        token_budget=token_budget,
        last_n=None,
        top_k=_expect_positive_int(value, "top_k", source),
    )


def load_memory_type(path: Path) -> MemoryTypeDefinition:
    with path.open("r", encoding="utf-8") as file_obj:
        raw = yaml.safe_load(file_obj) or {}

    if not isinstance(raw, dict):
        raise MemoryConfigError(f"{path}: expected top-level object")

    return MemoryTypeDefinition(
        identifier=_expect_non_empty_string(raw, "identifier", path),
        derivation=_load_derivation(raw, path),
        injection=_load_injection(raw, path),
    )


def load_memory_types(config_dir: Path) -> dict[str, MemoryTypeDefinition]:
    if not config_dir.exists():
        raise MemoryConfigError(f"Missing directory: {config_dir}")

    loaded: dict[str, MemoryTypeDefinition] = {}
    for path in sorted(config_dir.glob("*.yaml")):
        memory_type = load_memory_type(path)
        if memory_type.identifier in loaded:
            raise MemoryConfigError(f"Duplicate memory identifier: {memory_type.identifier}")
        loaded[memory_type.identifier] = memory_type

    if not loaded:
        raise MemoryConfigError(f"No memory configs found in: {config_dir}")

    return loaded


__all__ = [
    "DerivationStrategy",
    "InjectionStrategy",
    "MemoryConfigError",
    "MemoryTypeDefinition",
    "load_memory_types",
    "memory_config_dir",
]
