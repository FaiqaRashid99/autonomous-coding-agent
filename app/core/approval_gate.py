"""
A simple async approval gate used to pause execution (e.g. before running a
destructive terminal command, or when a revision loop is exhausted) until a
human responds via `POST /tasks/{id}/feedback`.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field


@dataclass
class PendingApproval:
    reason: str
    future: "asyncio.Future[bool]"


@dataclass
class ApprovalGate:
    task_id: str
    _pending: PendingApproval | None = field(default=None, repr=False)

    async def request(self, reason: str) -> bool:
        """Block until a human approves/rejects. Returns True if approved."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        self._pending = PendingApproval(reason=reason, future=future)
        try:
            return await future
        finally:
            self._pending = None

    def resolve(self, approved: bool) -> bool:
        """Called from the API layer when feedback arrives. Returns True if
        there was a pending approval to resolve."""
        if self._pending is not None and not self._pending.future.done():
            self._pending.future.set_result(approved)
            return True
        return False

    @property
    def is_pending(self) -> bool:
        return self._pending is not None

    @property
    def pending_reason(self) -> str | None:
        return self._pending.reason if self._pending else None
