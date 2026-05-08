"""Job persistence and polling runtime primitives."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4


JobStatus = Literal["queued", "running", "succeeded", "failed"]


@dataclass(frozen=True)
class Job:
    id: str
    job_type: str
    arguments: dict
    status: JobStatus
    created_at: str
    updated_at: str
    attempts: int
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    last_error: Optional[str] = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coerce_status(raw: object) -> JobStatus:
    if raw in {"queued", "running", "succeeded", "failed"}:
        return raw  # type: ignore[return-value]
    return "queued"


def _job_from_raw(raw: dict) -> Job:
    return Job(
        id=str(raw.get("id", "")),
        job_type=str(raw.get("job_type", "")),
        arguments=raw.get("arguments", {}) if isinstance(raw.get("arguments"), dict) else {},
        status=_coerce_status(raw.get("status")),
        created_at=str(raw.get("created_at", _now_iso())),
        updated_at=str(raw.get("updated_at", _now_iso())),
        attempts=int(raw.get("attempts", 0)),
        started_at=str(raw["started_at"]) if raw.get("started_at") is not None else None,
        finished_at=str(raw["finished_at"]) if raw.get("finished_at") is not None else None,
        last_error=str(raw["last_error"]) if raw.get("last_error") is not None else None,
    )


class JobFileRepository:
    def __init__(self, jobs_root: Path) -> None:
        self._jobs_root = jobs_root
        self._jobs_root.mkdir(parents=True, exist_ok=True)

    def create_job(self, *, job_type: str, arguments: dict | None = None) -> Job:
        now = _now_iso()
        job = Job(
            id=uuid4().hex,
            job_type=job_type,
            arguments=dict(arguments or {}),
            status="queued",
            created_at=now,
            updated_at=now,
            attempts=0,
        )
        self.save(job)
        return job

    def save(self, job: Job) -> None:
        path = self._job_path(job.id)
        path.write_text(json.dumps(asdict(job), indent=2, ensure_ascii=False), encoding="utf-8")

    def list_jobs(self) -> list[Job]:
        jobs: list[Job] = []
        for path in sorted(self._jobs_root.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            job = _job_from_raw(raw)
            if job.id:
                jobs.append(job)
        jobs.sort(key=lambda item: (item.created_at, item.id))
        return jobs

    def list_queued(self) -> list[Job]:
        return [job for job in self.list_jobs() if job.status == "queued"]

    def mark_running(self, job: Job) -> Job:
        now = _now_iso()
        updated = Job(
            id=job.id,
            job_type=job.job_type,
            arguments=job.arguments,
            status="running",
            created_at=job.created_at,
            updated_at=now,
            attempts=job.attempts + 1,
            started_at=now if job.started_at is None else job.started_at,
            finished_at=None,
            last_error=None,
        )
        self.save(updated)
        return updated

    def mark_succeeded(self, job: Job) -> Job:
        now = _now_iso()
        updated = Job(
            id=job.id,
            job_type=job.job_type,
            arguments=job.arguments,
            status="succeeded",
            created_at=job.created_at,
            updated_at=now,
            attempts=job.attempts,
            started_at=job.started_at,
            finished_at=now,
            last_error=None,
        )
        self.save(updated)
        return updated

    def mark_failed(self, job: Job, error: str) -> Job:
        now = _now_iso()
        updated = Job(
            id=job.id,
            job_type=job.job_type,
            arguments=job.arguments,
            status="failed",
            created_at=job.created_at,
            updated_at=now,
            attempts=job.attempts,
            started_at=job.started_at,
            finished_at=now,
            last_error=error.strip()[:4000] if error else "unknown error",
        )
        self.save(updated)
        return updated

    def _job_path(self, job_id: str) -> Path:
        return self._jobs_root / f"{job_id}.json"
