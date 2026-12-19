from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CreateTaskRequest(BaseModel):
    goal: str = Field(..., min_length=3, description="High-level software engineering goal.")
    codebase_path: str | None = Field(
        None, description="Absolute path on the server to an existing codebase to copy into the sandbox."
    )
    files: dict[str, str] | None = Field(
        None, description="Optional inline files as {relative_path: content} to seed the sandbox with."
    )


class CreateTaskResponse(BaseModel):
    task_id: str
    status: str
    goal: str


class TaskStatusResponse(BaseModel):
    task_id: str
    goal: str
    status: str
    created_at: float
    updated_at: float
    workspace_dir: str
    error: str | None = None
    state: dict[str, Any] = Field(default_factory=dict)
    pending_approval_reason: str | None = None


class TaskListResponse(BaseModel):
    tasks: list[TaskStatusResponse]


class FeedbackRequest(BaseModel):
    feedback: str = Field("", description="Free-text human feedback/guidance for the next revision.")
    approve_pending_action: bool | None = Field(
        None, description="If a destructive command is awaiting approval, true/false approves or rejects it."
    )


class FeedbackResponse(BaseModel):
    task_id: str
    accepted: bool
    message: str
