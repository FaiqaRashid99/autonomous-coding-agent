from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from app.agents.coordinator import run_task_graph
from app.api.auth import require_api_key
from app.api.models import (
    CreateTaskRequest,
    CreateTaskResponse,
    FeedbackRequest,
    FeedbackResponse,
    TaskListResponse,
    TaskStatusResponse,
)
from app.core.event_bus import event_bus_registry
from app.core.task_manager import task_manager

router = APIRouter(prefix="/tasks", tags=["tasks"], dependencies=[Depends(require_api_key)])


@router.post("", response_model=CreateTaskResponse, status_code=201)
async def create_task(payload: CreateTaskRequest) -> CreateTaskResponse:
    record = task_manager.create_task(
        goal=payload.goal, source_files=payload.files, source_path=payload.codebase_path
    )
    bus = event_bus_registry.get_or_create(record.task_id)

    # Run the LangGraph orchestration in the background so the API stays responsive.
    record.asyncio_task = asyncio.create_task(run_task_graph(record, bus))

    return CreateTaskResponse(task_id=record.task_id, status=record.status, goal=record.goal)


@router.get("", response_model=TaskListResponse)
async def list_tasks() -> TaskListResponse:
    records = task_manager.list_tasks()
    return TaskListResponse(tasks=[TaskStatusResponse(**r.to_public_dict()) for r in records])


@router.get("/{task_id}", response_model=TaskStatusResponse)
async def get_task(task_id: str) -> TaskStatusResponse:
    record = task_manager.get(task_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return TaskStatusResponse(**record.to_public_dict())


@router.post("/{task_id}/feedback", response_model=FeedbackResponse)
async def submit_feedback(task_id: str, payload: FeedbackRequest) -> FeedbackResponse:
    record = task_manager.get(task_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Task not found.")

    accepted = task_manager.submit_feedback(
        task_id, feedback=payload.feedback, approve_pending=payload.approve_pending_action
    )
    if not accepted:
        raise HTTPException(status_code=400, detail="Could not submit feedback for this task.")

    message = "Feedback recorded."
    if payload.approve_pending_action is not None:
        message += f" Pending action {'approved' if payload.approve_pending_action else 'rejected'}."
    return FeedbackResponse(task_id=task_id, accepted=True, message=message)
