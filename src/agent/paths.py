"""Shared filesystem path helpers for project config."""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return repository root path from the package source tree."""
    return Path(__file__).resolve().parents[2]


def agents_config_dir() -> Path:
    return project_root() / "configs" / "agents"


def memory_config_dir() -> Path:
    return project_root() / "configs" / "memory"


def memory_state_dir() -> Path:
    return project_root() / "state" / "memory"


def documents_storage_dir() -> Path:
    return project_root() / "storage" / "documents"


def rag_storage_dir() -> Path:
    return project_root() / "storage" / "rag"
