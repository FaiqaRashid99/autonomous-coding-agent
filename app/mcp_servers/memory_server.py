"""
Memory MCP Server.

Thin tool-call wrapper around `app.memory.long_term.LongTermMemory` and
`app.memory.short_term.ShortTermMemory`, so agents interact with memory
through the same tool-call protocol as filesystem/terminal access (uniform
observability + rate limiting).

IMPORTANT: `LongTermMemory.add`/`.query` are synchronous and, when backed by
ChromaDB, can perform *blocking* network I/O (e.g. downloading the default
embedding model on first use). Since this server's tool methods run on the
main asyncio event loop, calling them directly would freeze the entire
server — including unrelated requests from other clients — for the duration
of that blocking call. We offload them to a thread via `asyncio.to_thread`
so the event loop stays responsive regardless of ChromaDB's behavior.
"""
from __future__ import annotations

import asyncio

from app.mcp_servers.base import MCPServer
from app.memory.long_term import LongTermMemory
from app.memory.short_term import ShortTermMemory
from app.safety.rate_limiter import RateLimiter


class MemoryMCPServer(MCPServer):
    name = "memory"

    def __init__(self, short_term: ShortTermMemory, long_term: LongTermMemory, event_sink=None):
        super().__init__(event_sink=event_sink, rate_limiter=RateLimiter(max_calls=120, window_seconds=60))
        self.short_term = short_term
        self.long_term = long_term

        self.register("remember_decision", self._remember_decision,
                       "Persist a durable decision/pattern/lesson to long-term memory.")
        self.register("recall_similar", self._recall_similar,
                       "Retrieve past decisions/patterns relevant to a query.")
        self.register("get_short_term_context", self._get_short_term_context,
                       "Get the current task's short-term working context.")
        self.register("add_short_term_note", self._add_short_term_note,
                       "Add a note/intermediate result to the current task's short-term memory.")

    async def _remember_decision(self, text: str, category: str = "general", metadata: dict | None = None) -> dict:
        doc_id = await asyncio.to_thread(self.long_term.add, text=text, category=category, metadata=metadata or {})
        return {"stored": True, "id": doc_id}

    async def _recall_similar(self, query: str, k: int = 5, category: str | None = None) -> dict:
        results = await asyncio.to_thread(self.long_term.query, query, k=k, category=category)
        return {"results": results}

    async def _get_short_term_context(self) -> dict:
        return {"context": self.short_term.render()}

    async def _add_short_term_note(self, note: str, tag: str = "note") -> dict:
        self.short_term.add_note(tag=tag, note=note)
        return {"added": True}
