from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from app.api.auth import require_api_key
from app.core.event_bus import event_bus_registry
from app.core.task_manager import task_manager

router = APIRouter(prefix="/tasks", tags=["stream"], dependencies=[Depends(require_api_key)])


@router.get("/{task_id}/stream")
async def stream_task(task_id: str, request: Request):
    record = task_manager.get(task_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Task not found.")

    bus = event_bus_registry.get(task_id)
    if bus is None:
        raise HTTPException(status_code=404, detail="No event stream for this task.")

    queue = bus.subscribe()

    async def event_generator():
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield {"event": "heartbeat", "data": json.dumps({"ts": None})}
                    continue

                yield {"event": event.get("type", "message"), "data": json.dumps(event, default=str)}
                if event.get("type") == "stream_closed":
                    break
        finally:
            bus.unsubscribe(queue)

    return EventSourceResponse(event_generator())
