"""
Tester Agent.

Runs the test suite, linter, and type checker through the Terminal MCP
server and returns structured, detailed failure information for the
Debugger/Reviewer to act on.
"""
from __future__ import annotations

from app.agents.base import BaseAgent


class TesterAgent(BaseAgent):
    role = "tester"

    async def run_full_suite(self) -> dict:
        await self.think("Running test suite.")
        test_res = await self.terminal.call_tool("run_tests", path=".")

        await self.think("Running linter.")
        lint_res = await self.terminal.call_tool("run_lint", path=".")

        await self.think("Running type checker.")
        type_res = await self.terminal.call_tool("run_type_check", path=".")

        summary = self._summarize(test_res.data, lint_res.data, type_res.data)
        await self.think(summary)

        return {
            "test_result": test_res.data or {"executed": False, "success": False,
                                               "stdout": "", "stderr": test_res.error or ""},
            "lint_result": lint_res.data or {},
            "type_check_result": type_res.data or {},
        }

    def _summarize(self, test_data: dict | None, lint_data: dict | None, type_data: dict | None) -> str:
        test_data = test_data or {}
        parts = []
        if test_data.get("timed_out"):
            parts.append("Tests TIMED OUT.")
        elif not test_data.get("executed", False):
            parts.append(f"Tests could not run: {test_data.get('blocked_reason', 'unknown reason')}")
        else:
            parts.append(f"Tests {'PASSED' if test_data.get('success') else 'FAILED'} "
                          f"(exit code {test_data.get('return_code')}).")

        lint_data = lint_data or {}
        if lint_data.get("executed"):
            parts.append("Lint clean." if lint_data.get("success") else "Lint issues found.")

        type_data = type_data or {}
        if type_data.get("executed"):
            parts.append("Type check clean." if type_data.get("success") else "Type errors found.")

        return " ".join(parts)
