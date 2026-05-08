"""Tool port abstractions and built-in tool implementations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from urllib.parse import urlparse

import requests

from .jobs import JobFileRepository
from .tasks import Task, TaskFileRepository


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict


class ToolPort(Protocol):
    def list_tools(self) -> list[ToolSpec]:
        """Return all available tool specifications."""

    def run_tool(self, name: str, arguments: dict) -> dict:
        """Execute a tool and return a structured output payload."""


class CompositeToolPort:
    """Composes multiple ToolPort implementations into one registry."""

    def __init__(self, ports: list[ToolPort]) -> None:
        self._ports = ports
        self._tool_to_port: dict[str, ToolPort] = {}
        self._tool_specs: list[ToolSpec] = []
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        specs: list[ToolSpec] = []
        tool_to_port: dict[str, ToolPort] = {}
        for port in self._ports:
            for spec in port.list_tools():
                if spec.name in tool_to_port:
                    continue
                tool_to_port[spec.name] = port
                specs.append(spec)
        self._tool_specs = sorted(specs, key=lambda item: item.name)
        self._tool_to_port = tool_to_port

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tool_specs)

    def run_tool(self, name: str, arguments: dict) -> dict:
        port = self._tool_to_port.get(name)
        if port is None:
            return {"ok": False, "error": f"Unknown tool '{name}'"}
        return port.run_tool(name, arguments)


class BuiltinToolPort:
    """Builtin tools: datetime, job scheduling, and task management."""

    def __init__(
        self,
        jobs_repository: JobFileRepository,
        tasks_repository: TaskFileRepository,
    ) -> None:
        self._jobs_repository = jobs_repository
        self._tasks_repository = tasks_repository
        self._tools: dict[str, ToolSpec] = {
            "get_datetime": ToolSpec(
                name="get_datetime",
                description="Get current local datetime in ISO format.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            ),
            "schedule": ToolSpec(
                name="schedule",
                description=(
                    "Schedule a new runtime job by type with optional arguments. "
                    "Job is persisted under state/jobs/{id}.json."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "job_type": {"type": "string"},
                        "arguments": {
                            "type": "object",
                            "additionalProperties": True,
                        },
                    },
                    "required": ["job_type"],
                    "additionalProperties": False,
                },
            ),
            "task_create": ToolSpec(
                name="task_create",
                description="Create a task with an objective.",
                parameters={
                    "type": "object",
                    "properties": {
                        "objective": {"type": "string"},
                    },
                    "required": ["objective"],
                    "additionalProperties": False,
                },
            ),
            "task_get": ToolSpec(
                name="task_get",
                description="Get task details by id.",
                parameters={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string"},
                    },
                    "required": ["task_id"],
                    "additionalProperties": False,
                },
            ),
            "task_list": ToolSpec(
                name="task_list",
                description="List persisted tasks.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            ),
            "task_schedule": ToolSpec(
                name="task_schedule",
                description=(
                    "Schedule initial task execution (validate step). "
                    "Subsequent steps are scheduled by the runtime."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string"},
                    },
                    "required": ["task_id"],
                    "additionalProperties": False,
                },
            ),
            "fetch_website": ToolSpec(
                name="fetch_website",
                description=(
                    "Fetch a website URL and return response metadata and extracted text."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "max_chars": {"type": "integer"},
                        "timeout_seconds": {"type": "number"},
                    },
                    "required": ["url"],
                    "additionalProperties": False,
                },
            ),
        }

    def list_tools(self) -> list[ToolSpec]:
        return [self._tools[name] for name in sorted(self._tools.keys())]

    def run_tool(self, name: str, arguments: dict) -> dict:
        if name == "get_datetime":
            return self._get_datetime()
        if name == "schedule":
            return self._schedule(arguments)
        if name == "task_create":
            return self._task_create(arguments)
        if name == "task_get":
            return self._task_get(arguments)
        if name == "task_list":
            return self._task_list()
        if name == "task_schedule":
            return self._task_schedule(arguments)
        if name == "fetch_website":
            return self._fetch_website(arguments)
        return {"ok": False, "error": f"Unknown tool '{name}'"}

    def _get_datetime(self) -> dict:
        now = datetime.now().astimezone()
        return {
            "ok": True,
            "datetime_iso": now.isoformat(),
            "timezone": str(now.tzinfo),
        }

    def _schedule(self, arguments: dict) -> dict:
        job_type = arguments.get("job_type")
        payload = arguments.get("arguments", {})
        if not isinstance(job_type, str) or not job_type.strip():
            return {"ok": False, "error": "Invalid arguments: job_type must be a non-empty string"}
        if job_type.strip() == "task_step":
            return {
                "ok": False,
                "error": (
                    "Direct scheduling of 'task_step' is not allowed. "
                    "Use task_schedule to enqueue the initial validate step."
                ),
            }
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            return {"ok": False, "error": "Invalid arguments: arguments must be an object"}
        job = self._jobs_repository.create_job(
            job_type=job_type.strip(),
            arguments=payload,
        )
        return {
            "ok": True,
            "job": {
                "id": job.id,
                "job_type": job.job_type,
                "status": job.status,
                "created_at": job.created_at,
            },
        }

    def _task_create(self, arguments: dict) -> dict:
        objective = arguments.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            return {"ok": False, "error": "Invalid arguments: objective must be a non-empty string"}
        task = self._tasks_repository.create_task(objective=objective.strip())
        return {"ok": True, "task": _task_to_dict(task)}

    def _task_get(self, arguments: dict) -> dict:
        task_id = arguments.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            return {"ok": False, "error": "Invalid arguments: task_id must be a non-empty string"}
        task = self._tasks_repository.get(task_id.strip())
        if task is None:
            return {"ok": False, "error": "Task not found"}
        return {"ok": True, "task": _task_to_dict(task)}

    def _task_list(self) -> dict:
        tasks = [_task_to_dict(task) for task in self._tasks_repository.list_tasks()]
        return {"ok": True, "tasks": tasks}

    def _task_schedule(self, arguments: dict) -> dict:
        task_id = arguments.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            return {"ok": False, "error": "Invalid arguments: task_id must be a non-empty string"}
        task = self._tasks_repository.get(task_id.strip())
        if task is None:
            return {"ok": False, "error": "Task not found"}
        if task.status in {"failed", "completed"}:
            return {
                "ok": False,
                "error": f"Task is already terminal (status={task.status})",
            }
        if task.status not in {"created", "validate_queued"}:
            return {
                "ok": False,
                "error": (
                    "Task can only be initially scheduled from 'created' "
                    f"(current status={task.status})"
                ),
            }
        step = "validate"
        queued_status = "validate_queued"
        task = self._tasks_repository.update(task, status=queued_status, last_error=None)
        job = self._jobs_repository.create_job(
            job_type="task_step",
            arguments={"task_id": task.id, "step": step},
        )
        return {
            "ok": True,
            "task": _task_to_dict(task),
            "job": {
                "id": job.id,
                "job_type": job.job_type,
                "status": job.status,
                "created_at": job.created_at,
            },
        }

    def _fetch_website(self, arguments: dict) -> dict:
        url = arguments.get("url")
        max_chars = arguments.get("max_chars", 8000)
        timeout_seconds = arguments.get("timeout_seconds", 15.0)

        if not isinstance(url, str) or not url.strip():
            return {"ok": False, "error": "Invalid arguments: url must be a non-empty string"}
        if isinstance(max_chars, bool) or not isinstance(max_chars, int):
            return {"ok": False, "error": "Invalid arguments: max_chars must be an integer"}
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
            return {"ok": False, "error": "Invalid arguments: timeout_seconds must be a number"}
        if max_chars <= 0:
            return {"ok": False, "error": "Invalid arguments: max_chars must be > 0"}
        if float(timeout_seconds) <= 0:
            return {"ok": False, "error": "Invalid arguments: timeout_seconds must be > 0"}

        cleaned_url = url.strip()
        parsed = urlparse(cleaned_url)
        if parsed.scheme not in {"http", "https"}:
            return {"ok": False, "error": "Invalid url scheme: only http/https are allowed"}

        try:
            response = requests.get(
                cleaned_url,
                timeout=float(timeout_seconds),
                headers={"User-Agent": "openai-chat-cli/0.1.0"},
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            return {"ok": False, "error": f"Request failed: {exc}"}

        text = response.text or ""
        truncated = text[:max_chars]
        return {
            "ok": True,
            "url": cleaned_url,
            "final_url": str(response.url),
            "status_code": int(response.status_code),
            "content_type": str(response.headers.get("content-type", "")),
            "text": truncated,
            "truncated": len(text) > len(truncated),
            "total_chars": len(text),
            "returned_chars": len(truncated),
        }


def _task_to_dict(task: Task) -> dict:
    return {
        "id": task.id,
        "objective": task.objective,
        "status": task.status,
        "created_at": task.created_at,
        "updated_at": task.updated_at,
        "validation": task.validation,
        "plan": task.plan,
        "result": task.result,
        "last_error": task.last_error,
    }
