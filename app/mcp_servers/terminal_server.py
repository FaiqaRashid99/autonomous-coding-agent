"""
Terminal / Command MCP Server.

Executes allowlisted shell commands inside the sandboxed workspace directory
only, with a hard timeout, output size caps, and destructive-command
interception that routes to a human-approval queue instead of executing.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Awaitable, Callable

from app.config import settings
from app.mcp_servers.base import MCPServer
from app.safety.policies import check_command
from app.safety.rate_limiter import RateLimiter

MAX_OUTPUT_CHARS = 20_000

ApprovalRequestFn = Callable[[str, str], Awaitable[bool]]
"""Signature: (command, reason) -> approved (bool). Wired up by the coordinator
to pause the graph and wait for a human /feedback call."""


class TerminalMCPServer(MCPServer):
    name = "terminal"

    def __init__(self, event_sink=None, root: Path | None = None,
                 approval_callback: ApprovalRequestFn | None = None):
        super().__init__(event_sink=event_sink, rate_limiter=RateLimiter(max_calls=40, window_seconds=60))
        self.root = (root or settings.workspace_path).resolve()
        self.approval_callback = approval_callback

        self.register("run_command", self._run_command,
                       "Run an allowlisted shell command inside the sandboxed workspace.")
        self.register("run_tests", self._run_tests, "Run the test suite (pytest) and return structured results.")
        self.register("run_lint", self._run_lint, "Run a linter (ruff) over the workspace.")
        self.register("run_type_check", self._run_type_check, "Run a type checker (mypy) over the workspace.")

    async def _execute(self, command_line: str, cwd: Path | None = None) -> dict:
        check_result = check_command(command_line)

        if check_result.requires_human_approval:
            approved = False
            if self.approval_callback is not None:
                approved = await self.approval_callback(command_line, check_result.reason)
            if not approved:
                return {
                    "command": command_line,
                    "executed": False,
                    "blocked_reason": check_result.reason,
                    "requires_human_approval": True,
                }

        if not check_result.allowed and not check_result.requires_human_approval:
            return {"command": command_line, "executed": False, "blocked_reason": check_result.reason}

        try:
            proc = await asyncio.create_subprocess_shell(
                command_line,
                cwd=str(cwd or self.root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=settings.command_timeout_seconds
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return {
                    "command": command_line, "executed": True, "timed_out": True,
                    "return_code": None, "stdout": "", "stderr": "Command timed out.",
                }

            stdout = stdout_b.decode("utf-8", errors="replace")[:MAX_OUTPUT_CHARS]
            stderr = stderr_b.decode("utf-8", errors="replace")[:MAX_OUTPUT_CHARS]
            return {
                "command": command_line, "executed": True, "timed_out": False,
                "return_code": proc.returncode, "stdout": stdout, "stderr": stderr,
                "success": proc.returncode == 0,
            }
        except FileNotFoundError as exc:
            return {"command": command_line, "executed": False, "blocked_reason": str(exc)}

    async def _run_command(self, command: str) -> dict:
        return await self._execute(command)

    async def _run_tests(self, path: str = ".", extra_args: str = "") -> dict:
        cmd = f"pytest {path} -q {extra_args}".strip()
        result = await self._execute(cmd)
        result["kind"] = "test_run"
        return result

    async def _run_lint(self, path: str = ".") -> dict:
        cmd = f"ruff check {path}"
        result = await self._execute(cmd)
        result["kind"] = "lint_run"
        return result

    async def _run_type_check(self, path: str = ".") -> dict:
        cmd = f"mypy {path}"
        result = await self._execute(cmd)
        result["kind"] = "type_check_run"
        return result
