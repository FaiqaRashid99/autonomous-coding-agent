"""
Task Manager.

Owns the lifecycle of every coding task: creation, background execution of
the LangGraph orchestration, status tracking, and wiring together each
task's isolated workspace, event bus, approval gate, and memory.

Runs tasks as asyncio background tasks (not FastAPI BackgroundTasks) so the
API can stream live progress via SSE while the graph is still executing.
"""
from __future__ import annotations

import asyncio
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import settings
from app.core.approval_gate import ApprovalGate
from app.core.event_bus import event_bus_registry
from app.core.logging_utils import get_logger
from app.core.state import AgentState

logger = get_logger(__name__)


@dataclass
class TaskRecord:
    task_id: str
    goal: str
    status: str = "pending"  # pending|running|awaiting_feedback|completed|failed
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    workspace_dir: str = ""
    state: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    asyncio_task: asyncio.Task | None = None
    approval_gate: ApprovalGate | None = None
    feedback_queue: list[str] = field(default_factory=list)
    human_feedback_event: asyncio.Event | None = None

    def to_public_dict(self) -> dict:
        d = {
            "task_id": self.task_id,
            "goal": self.goal,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "workspace_dir": self.workspace_dir,
            "error": self.error,
        }
        # Expose the safe/public subset of state.
        public_state_keys = [
            "plan", "plan_steps", "file_changes", "test_result", "lint_result",
            "type_check_result", "evaluation", "revision_count", "debug_attempts",
            "status", "final_summary", "awaiting_approval",
        ]
        d["state"] = {k: self.state.get(k) for k in public_state_keys if k in self.state}
        if self.approval_gate and self.approval_gate.is_pending:
            d["pending_approval_reason"] = self.approval_gate.pending_reason
        return d


class TaskManager:
    def __init__(self) -> None:
        self._tasks: dict[str, TaskRecord] = {}

    def create_task(self, goal: str, source_files: dict[str, str] | None = None,
                     source_path: str | None = None) -> TaskRecord:
        task_id = str(uuid.uuid4())
        workspace_dir = settings.workspace_path / task_id
        workspace_dir.mkdir(parents=True, exist_ok=True)

        if source_path:
            src = Path(source_path)
            if src.exists():
                if src.is_dir():
                    shutil.copytree(src, workspace_dir, dirs_exist_ok=True)
                else:
                    shutil.copy(src, workspace_dir / src.name)

        if source_files:
            for rel_path, content in source_files.items():
                dest = (workspace_dir / rel_path).resolve()
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

        record = TaskRecord(
            task_id=task_id,
            goal=goal,
            workspace_dir=str(workspace_dir),
            approval_gate=ApprovalGate(task_id=task_id),
        )
        self._tasks[task_id] = record
        event_bus_registry.get_or_create(task_id)  # pre-create so early subscribers don't 404
        logger.info("Created task %s: %s", task_id, goal)
        return record

    def get(self, task_id: str) -> TaskRecord | None:
        return self._tasks.get(task_id)

    def list_tasks(self) -> list[TaskRecord]:
        return sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)

    def update_status(self, task_id: str, status: str, error: str | None = None) -> None:
        record = self._tasks.get(task_id)
        if record:
            record.status = status
            record.updated_at = time.time()
            if error:
                record.error = error

    def update_state(self, task_id: str, state: AgentState) -> None:
        record = self._tasks.get(task_id)
        if record:
            record.state = dict(state)
            record.updated_at = time.time()

    def submit_feedback(self, task_id: str, feedback: str, approve_pending: bool | None = None) -> bool:
        record = self._tasks.get(task_id)
        if not record:
            return False
        if feedback:
            record.feedback_queue.append(feedback)
        if approve_pending is not None and record.approval_gate:
            record.approval_gate.resolve(approve_pending)
        # Wake up a node blocked in `await_human` waiting on new feedback text.
        event = getattr(record, "human_feedback_event", None)
        if event is not None and feedback:
            event.set()
        return True


task_manager = TaskManager()
