"""
Base class for MCP-style tool servers.

Each server exposes a set of named "tools" (methods). All calls go through
`call_tool`, which centralizes: rate limiting, structured error handling,
and observability (every call is logged via the injected event sink).

This intentionally mimics the shape of a real MCP server (tool registry +
JSON-serializable calls) without pulling in an external protocol dependency,
so the same design can be swapped for a real `mcp` SDK server later with
minimal changes to agent code.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from app.safety.rate_limiter import RateLimitExceeded, RateLimiter


@dataclass
class ToolResult:
    ok: bool
    tool: str
    data: Any = None
    error: str | None = None
    duration_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "tool": self.tool,
            "data": self.data,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 2),
        }


ToolFn = Callable[..., Awaitable[Any]]


@dataclass
class ToolSpec:
    name: str
    fn: ToolFn
    description: str
    requires_approval: bool = False


class MCPServer:
    """Base class all MCP-style tool servers inherit from."""

    name: str = "base"

    def __init__(self, event_sink: Callable[[dict], Awaitable[None]] | None = None,
                 rate_limiter: RateLimiter | None = None):
        self._tools: dict[str, ToolSpec] = {}
        self._event_sink = event_sink
        self._rate_limiter = rate_limiter or RateLimiter(max_calls=60, window_seconds=60)

    def register(self, name: str, fn: ToolFn, description: str, requires_approval: bool = False) -> None:
        self._tools[name] = ToolSpec(name=name, fn=fn, description=description,
                                      requires_approval=requires_approval)

    def list_tools(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "requires_approval": t.requires_approval}
            for t in self._tools.values()
        ]

    async def _emit(self, event: dict) -> None:
        if self._event_sink is not None:
            await self._event_sink(event)

    async def call_tool(self, tool_name: str, **kwargs: Any) -> ToolResult:
        start = time.perf_counter()
        rate_key = f"{self.name}:{tool_name}"

        await self._emit({
            "type": "tool_call",
            "server": self.name,
            "tool": tool_name,
            "args": _safe_repr_args(kwargs),
        })

        if tool_name not in self._tools:
            result = ToolResult(ok=False, tool=tool_name, error=f"Unknown tool '{tool_name}' on server '{self.name}'.")
            await self._emit({"type": "tool_result", "server": self.name, **result.to_dict()})
            return result

        try:
            self._rate_limiter.check(rate_key)
            spec = self._tools[tool_name]
            data = await spec.fn(**kwargs)
            duration = (time.perf_counter() - start) * 1000
            result = ToolResult(ok=True, tool=tool_name, data=data, duration_ms=duration)
        except RateLimitExceeded as exc:
            result = ToolResult(ok=False, tool=tool_name, error=str(exc),
                                 duration_ms=(time.perf_counter() - start) * 1000)
        except Exception as exc:  # noqa: BLE001 - we want to surface all tool errors to the agent
            tb = traceback.format_exc(limit=3)
            result = ToolResult(
                ok=False, tool=tool_name, error=f"{type(exc).__name__}: {exc}\n{tb}",
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        await self._emit({"type": "tool_result", "server": self.name, **result.to_dict()})
        return result


def _safe_repr_args(kwargs: dict) -> dict:
    """Truncate large arguments (e.g. file content) before logging/streaming."""
    out = {}
    for k, v in kwargs.items():
        if isinstance(v, str) and len(v) > 400:
            out[k] = v[:400] + f"... [truncated, {len(v)} chars total]"
        else:
            out[k] = v
    return out
