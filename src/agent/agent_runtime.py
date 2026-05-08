"""Single-threaded polling runtime for queued jobs."""

from __future__ import annotations

import time
from typing import Mapping

from .jobs import Job, JobFileRepository
from .runtime_processors import JobProcessor


class AgentRuntime:
    def __init__(
        self,
        *,
        repository: JobFileRepository,
        processors: Mapping[str, JobProcessor],
    ) -> None:
        self._repository = repository
        self._processors = dict(processors)

    def run_once(self) -> int:
        queued = self._repository.list_queued()
        if not queued:
            return 0
        handled = 0
        for job in queued:
            handled += 1
            self._execute_job(job)
        return handled

    def run_polling(self, *, poll_interval_seconds: float) -> None:
        interval = poll_interval_seconds if poll_interval_seconds > 0 else 1.0
        print(f"[runtime] polling started interval={interval:.2f}s")
        while True:
            handled = self.run_once()
            if handled == 0:
                time.sleep(interval)

    def _execute_job(self, job: Job) -> None:
        running = self._repository.mark_running(job)
        processor = self._processors.get(running.job_type)
        if processor is None:
            self._repository.mark_failed(running, f"No processor registered for '{running.job_type}'")
            print(
                f"[runtime] failed job_id={running.id} reason=no_processor "
                f"job_type={running.job_type}"
            )
            return

        try:
            processor.process(running)
            self._repository.mark_succeeded(running)
            print(f"[runtime] succeeded job_id={running.id} job_type={running.job_type}")
        except Exception as exc:  # noqa: BLE001
            self._repository.mark_failed(running, str(exc))
            print(
                f"[runtime] failed job_id={running.id} job_type={running.job_type} error={exc}"
            )
