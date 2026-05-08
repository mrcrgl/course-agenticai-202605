"""Task persistence for multi-step objective execution."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4


TaskStatus = Literal[
    "created",
    "validate_queued",
    "validating",
    "validated",
    "plan_queued",
    "planning",
    "planned",
    "work_queued",
    "working",
    "completed",
    "failed",
]


@dataclass(frozen=True)
class Task:
    id: str
    objective: str
    status: TaskStatus
    created_at: str
    updated_at: str
    validation: dict = field(default_factory=dict)
    plan: dict = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    last_error: Optional[str] = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coerce_status(raw: object) -> TaskStatus:
    allowed: set[str] = {
        "created",
        "validate_queued",
        "validating",
        "validated",
        "plan_queued",
        "planning",
        "planned",
        "work_queued",
        "working",
        "completed",
        "failed",
    }
    if isinstance(raw, str) and raw in allowed:
        return raw  # type: ignore[return-value]
    return "created"


def _task_from_raw(raw: dict) -> Task:
    return Task(
        id=str(raw.get("id", "")),
        objective=str(raw.get("objective", "")),
        status=_coerce_status(raw.get("status")),
        created_at=str(raw.get("created_at", _now_iso())),
        updated_at=str(raw.get("updated_at", _now_iso())),
        validation=raw.get("validation", {}) if isinstance(raw.get("validation"), dict) else {},
        plan=raw.get("plan", {}) if isinstance(raw.get("plan"), dict) else {},
        result=raw.get("result", {}) if isinstance(raw.get("result"), dict) else {},
        last_error=str(raw["last_error"]) if raw.get("last_error") is not None else None,
    )


class TaskFileRepository:
    def __init__(self, tasks_root: Path) -> None:
        self._tasks_root = tasks_root
        self._tasks_root.mkdir(parents=True, exist_ok=True)

    def create_task(self, *, objective: str) -> Task:
        now = _now_iso()
        task = Task(
            id=uuid4().hex,
            objective=objective.strip(),
            status="created",
            created_at=now,
            updated_at=now,
        )
        self.save(task)
        return task

    def save(self, task: Task) -> None:
        path = self._task_path(task.id)
        path.write_text(json.dumps(asdict(task), indent=2, ensure_ascii=False), encoding="utf-8")

    def get(self, task_id: str) -> Optional[Task]:
        path = self._task_path(task_id)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(raw, dict):
            return None
        task = _task_from_raw(raw)
        return task if task.id else None

    def list_tasks(self) -> list[Task]:
        items: list[Task] = []
        for path in sorted(self._tasks_root.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            task = _task_from_raw(raw)
            if task.id:
                items.append(task)
        items.sort(key=lambda item: (item.created_at, item.id))
        return items

    def update(
        self,
        task: Task,
        *,
        status: Optional[TaskStatus] = None,
        objective: Optional[str] = None,
        validation: Optional[dict] = None,
        plan: Optional[dict] = None,
        result: Optional[dict] = None,
        last_error: Optional[str] = None,
    ) -> Task:
        updated = Task(
            id=task.id,
            objective=objective if objective is not None else task.objective,
            status=status if status is not None else task.status,
            created_at=task.created_at,
            updated_at=_now_iso(),
            validation=validation if validation is not None else task.validation,
            plan=plan if plan is not None else task.plan,
            result=result if result is not None else task.result,
            last_error=last_error if last_error is not None else task.last_error,
        )
        self.save(updated)
        return updated

    def mark_failed(self, task: Task, error: str) -> Task:
        return self.update(
            task,
            status="failed",
            last_error=error.strip()[:4000] if error else "unknown error",
        )

    def _task_path(self, task_id: str) -> Path:
        return self._tasks_root / f"{task_id}.json"
