"""Processor implementations for job runtime."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol

from .jobs import Job
from .jobs import JobFileRepository
from .llm_tools import run_turn_with_tools
from .tasks import Task, TaskFileRepository
from .tools_port import ToolPort, ToolSpec


class JobProcessor(Protocol):
    def process(self, job: Job) -> None:
        """Execute one job."""


@dataclass(frozen=True)
class EchoProcessor:
    def process(self, job: Job) -> None:
        message = job.arguments.get("message", "") if isinstance(job.arguments, dict) else ""
        print(
            f"[runtime] echo job_id={job.id} job_type={job.job_type} "
            f"message={str(message).strip()}"
        )


class TaskProcessor:
    def __init__(
        self,
        *,
        openai_client,
        jobs_repository: JobFileRepository,
        tasks_repository: TaskFileRepository,
        tool_port: ToolPort,
        tool_specs: list[ToolSpec],
        model: str | None = None,
    ) -> None:
        self._client = openai_client
        self._jobs_repository = jobs_repository
        self._tasks_repository = tasks_repository
        self._tool_port = tool_port
        self._tool_specs = tool_specs
        self._model = model or os.getenv("AGENT_RUNTIME_MODEL", "gpt-5")

    def process(self, job: Job) -> None:
        args = job.arguments if isinstance(job.arguments, dict) else {}
        task_id = args.get("task_id")
        step = args.get("step")
        if not isinstance(task_id, str) or not task_id.strip():
            raise RuntimeError("task_step job requires task_id")
        if not isinstance(step, str) or step not in {"validate", "plan", "work"}:
            raise RuntimeError("task_step job requires step in {validate, plan, work}")

        task = self._tasks_repository.get(task_id.strip())
        if task is None:
            raise RuntimeError(f"Task not found: {task_id}")
        if task.status in {"failed", "completed"}:
            print(
                f"[runtime] task_step ignored task_id={task.id} "
                f"step={step} status={task.status}"
            )
            return

        try:
            if step == "validate":
                self._process_validate(task)
                return
            if step == "plan":
                self._process_plan(task)
                return
            self._process_work(task)
        except Exception as exc:
            latest = self._tasks_repository.get(task.id) or task
            self._tasks_repository.mark_failed(latest, str(exc))
            raise

    def _process_validate(self, task: Task) -> None:
        if task.status not in {"created", "validate_queued"}:
            raise RuntimeError(
                f"Cannot run validate from status={task.status}; expected created|validate_queued"
            )
        task = self._tasks_repository.update(task, status="validating", last_error=None)
        prompt = (
            "Validate whether the objective is clear enough to execute.\n"
            "Return only JSON with keys: is_clear (bool), clarified_objective (string), reason (string).\n"
            "If unclear, set is_clear=false and provide reason.\n\n"
            f"Objective:\n{task.objective}"
        )
        data = self._json_response(prompt, schema_name="task_validate")
        is_clear = bool(data.get("is_clear"))
        clarified = data.get("clarified_objective", task.objective)
        reason = data.get("reason", "")
        if not isinstance(clarified, str):
            clarified = task.objective
        if not isinstance(reason, str):
            reason = ""
        task = self._tasks_repository.update(
            task,
            status="validated" if is_clear else "failed",
            objective=clarified.strip() or task.objective,
            validation={
                "is_clear": is_clear,
                "reason": reason,
                "clarified_objective": clarified,
            },
            last_error=None if is_clear else (reason or "objective is not clear"),
        )
        if not is_clear:
            return
        self._tasks_repository.update(task, status="plan_queued")
        self._jobs_repository.create_job(
            job_type="task_step",
            arguments={"task_id": task.id, "step": "plan"},
        )

    def _process_plan(self, task: Task) -> None:
        if task.status not in {"validated", "plan_queued"}:
            raise RuntimeError(
                f"Cannot run plan from status={task.status}; expected validated|plan_queued"
            )
        task = self._tasks_repository.update(task, status="planning", last_error=None)
        prompt = (
            "Create an execution plan for the objective.\n"
            "Return only JSON with keys: summary (string), steps (array of strings).\n\n"
            f"Objective:\n{task.objective}"
        )
        data = self._json_response(prompt, schema_name="task_plan")
        summary = data.get("summary", "")
        steps = data.get("steps", [])
        if not isinstance(summary, str):
            summary = ""
        if not isinstance(steps, list):
            steps = []
        normalized_steps = [str(item).strip() for item in steps if str(item).strip()]
        task = self._tasks_repository.update(
            task,
            status="planned",
            plan={"summary": summary, "steps": normalized_steps},
            last_error=None,
        )
        self._tasks_repository.update(task, status="work_queued")
        self._jobs_repository.create_job(
            job_type="task_step",
            arguments={"task_id": task.id, "step": "work"},
        )

    def _process_work(self, task: Task) -> None:
        if task.status not in {"planned", "work_queued"}:
            raise RuntimeError(
                f"Cannot run work from status={task.status}; expected planned|work_queued"
            )
        task = self._tasks_repository.update(task, status="working", last_error=None)
        plan_summary = task.plan.get("summary", "") if isinstance(task.plan, dict) else ""
        plan_steps = task.plan.get("steps", []) if isinstance(task.plan, dict) else []
        if not isinstance(plan_steps, list):
            plan_steps = []
        plan_lines = "\n".join(f"- {str(item)}" for item in plan_steps)

        system_prompt = (
            "You are executing a task objective. Use tools when useful. "
            "Be concise and practical. Return final outcome."
        )
        user_text = (
            "Execute this task objective.\n\n"
            f"Objective:\n{task.objective}\n\n"
            f"Plan summary:\n{plan_summary}\n\n"
            "Plan steps:\n"
            f"{plan_lines}"
        )
        turn = run_turn_with_tools(
            client=self._client,
            model=self._model,
            user_text=user_text,
            previous_response_id=None,
            system_prompt=system_prompt,
            tool_port=self._tool_port,
            enabled_tool_specs=self._tool_specs,
        )
        self._tasks_repository.update(
            task,
            status="completed",
            result={
                "assistant_text": turn.assistant_text,
                "tool_calls": turn.tool_calls,
                "response_id": turn.response_id,
            },
            last_error=None,
        )

    def _json_response(self, prompt: str, *, schema_name: str) -> dict:
        schema = {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        }
        try:
            response = self._client.responses.create(
                model=self._model,
                input=prompt,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "schema": schema,
                        "strict": False,
                    }
                },
            )
            text = str(getattr(response, "output_text", "") or "").strip()
            if text:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
        except Exception:
            pass

        response = self._client.responses.create(
            model=self._model,
            input=(
                "Return only valid JSON object.\n"
                "Do not include markdown fences.\n\n"
                f"{prompt}"
            ),
        )
        text = str(getattr(response, "output_text", "") or "").strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        return {}
