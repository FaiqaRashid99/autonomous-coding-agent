"""
Per-task async event bus.

Every agent thought, tool call, tool result, evaluation, and status change
is published here. The FastAPI `/tasks/{id}/stream` endpoint subscribes and
forwards events as Server-Sent Events. Also doubles as the persistent
observability log for a task (nothing is lost even if no client is
currently streaming).
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskEventBus:
    task_id: str
    _subscribers: list[asyncio.Queue] = field(default_factory=list)
    _log: list[dict[str, Any]] = field(default_factory=list)
    _closed: bool = False

    async def publish(self, event: dict[str, Any]) -> None:
        event = {"ts": time.time(), "task_id": self.task_id, **event}
        self._log.append(event)
        for q in list(self._subscribers):
            await q.put(event)

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        # Replay history so late subscribers see everything so far.
        for event in self._log:
            q.put_nowait(event)
        if self._closed:
            q.put_nowait({"type": "stream_closed"})
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    async def close(self) -> None:
        self._closed = True
        await self.publish({"type": "stream_closed"})

    @property
    def log(self) -> list[dict[str, Any]]:
        return list(self._log)


class EventBusRegistry:
    """Holds one TaskEventBus per task_id."""

    def __init__(self) -> None:
        self._buses: dict[str, TaskEventBus] = {}

    def get_or_create(self, task_id: str) -> TaskEventBus:
        if task_id not in self._buses:
            self._buses[task_id] = TaskEventBus(task_id=task_id)
        return self._buses[task_id]

    def get(self, task_id: str) -> TaskEventBus | None:
        return self._buses.get(task_id)


event_bus_registry = EventBusRegistry()
