"""
Reviewer / Critic Agent.

Wraps the `Evaluator` (multi-dimensional evaluation pipeline) and turns its
report into agent events + a decision on whether to accept, revise, or
escalate to the Debugger.
"""
from __future__ import annotations

from app.agents.base import BaseAgent
from app.evaluation.evaluator import Evaluator
from app.evaluation.models import EvaluationReport


class ReviewerAgent(BaseAgent):
    role = "reviewer"

    def __init__(self, *args, evaluator: Evaluator, **kwargs):
        super().__init__(*args, **kwargs)
        self.evaluator = evaluator

    async def review(
        self,
        goal: str,
        plan: str,
        file_changes: list[dict],
        test_result: dict,
        lint_result: dict | None = None,
    ) -> EvaluationReport:
        await self.think("Performing multi-dimensional code review.")

        code_context_parts = []
        for change in file_changes:
            read = await self.fs.call_tool("read_file", path=change["path"])
            if read.ok:
                code_context_parts.append(f"### {change['path']}\n{read.data['content']}")
        code_context = "\n\n".join(code_context_parts)

        report = await self.evaluator.evaluate(
            goal=goal, plan=plan, file_changes=file_changes,
            code_context=code_context, test_result=test_result, lint_result=lint_result,
        )

        await self.think(
            f"Review complete — overall score {report.overall_score}/10 "
            f"({'PASSED' if report.passed_threshold else 'NEEDS REVISION'})."
        )
        if report.critical_issues:
            await self.think(f"Critical issues found: {report.critical_issues}")

        # Persist durable lessons to long-term memory for future tasks.
        if report.passed_threshold:
            await self.memory.call_tool(
                "remember_decision",
                text=f"Goal: {goal}\nAccepted solution summary: {report.summary}",
                category="accepted_pattern",
            )
        elif report.critical_issues:
            await self.memory.call_tool(
                "remember_decision",
                text=f"Goal: {goal}\nCritical issue(s) encountered: {'; '.join(report.critical_issues)}",
                category="pitfall",
            )

        return report
