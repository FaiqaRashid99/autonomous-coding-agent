"""Base class shared by all agents (Planner, Coder, Tester, Reviewer, Debugger)."""
from __future__ import annotations

from typing import Awaitable, Callable

from app.llm.client import LLMClient
from app.mcp_servers.filesystem_server import FilesystemMCPServer
from app.mcp_servers.memory_server import MemoryMCPServer
from app.mcp_servers.terminal_server import TerminalMCPServer

EventEmitter = Callable[[dict], Awaitable[None]]


class BaseAgent:
    role: str = "agent"

    def __init__(
        self,
        llm: LLMClient,
        fs: FilesystemMCPServer,
        terminal: TerminalMCPServer,
        memory: MemoryMCPServer,
        emit: EventEmitter,
    ):
        self.llm = llm
        self.fs = fs
        self.terminal = terminal
        self.memory = memory
        self.emit = emit

    async def think(self, message: str) -> None:
        """Emit an observable 'thought' event — the agent's reasoning trace,
        distinct from raw tool calls, so the UI/log can show a clean narrative."""
        await self.emit({"type": "agent_thought", "agent": self.role, "message": message})

    async def error(self, message: str) -> None:
        await self.emit({"type": "agent_error", "agent": self.role, "message": message})
