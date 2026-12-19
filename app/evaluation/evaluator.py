"""
Multi-stage evaluation pipeline.

Evaluates the current solution across seven dimensions using the LLM as a
structured judge, then combines with objective signals (test pass/fail,
lint/type-check results) to produce a final EvaluationReport.
"""
from __future__ import annotations

from app.config import settings
from app.evaluation.models import DimensionScore, EvaluationReport
from app.llm.client import LLMClient

DIMENSIONS = [
    "functional_correctness",
    "test_coverage_and_passing",
    "code_quality",
    "error_handling_and_edge_cases",
    "security",
    "codebase_consistency",
]

EVAL_SYSTEM_PROMPT = """You are a rigorous, senior staff-level code reviewer acting as an automated
quality gate for an autonomous coding agent. You are skeptical by default: you do not accept
claims of correctness without evidence (test results, code shown). You produce structured,
actionable, specific feedback — never vague platitudes like "looks good".

You MUST respond with a single valid JSON object only, matching this schema:
{
  "dimensions": [
    {"dimension": "functional_correctness", "score": <0-10>, "feedback": "<specific feedback>"},
    {"dimension": "test_coverage_and_passing", "score": <0-10>, "feedback": "..."},
    {"dimension": "code_quality", "score": <0-10>, "feedback": "..."},
    {"dimension": "error_handling_and_edge_cases", "score": <0-10>, "feedback": "..."},
    {"dimension": "security", "score": <0-10>, "feedback": "..."},
    {"dimension": "codebase_consistency", "score": <0-10>, "feedback": "..."}
  ],
  "summary": "<2-4 sentence overall summary>",
  "actionable_feedback": ["<specific, concrete fix #1>", "..."],
  "critical_issues": ["<any blocking issue, e.g. failing tests, security hole>"]
}
"""

EVAL_USER_TEMPLATE = """ORIGINAL GOAL:
{goal}

IMPLEMENTATION PLAN:
{plan}

FILES CHANGED (path: summary):
{file_changes}

FULL DIFFS / CURRENT FILE CONTENTS:
{code_context}

TEST EXECUTION RESULT:
success={test_success} return_code={test_rc}
STDOUT (truncated):
{test_stdout}
STDERR (truncated):
{test_stderr}

LINT RESULT:
{lint_result}

Evaluate this implementation across all six required dimensions. Be specific: reference actual
file names, function names, and concrete behaviors. If tests failed, functional_correctness and
test_coverage_and_passing must both be scored low (<=4) regardless of how good the code looks.
"""


class Evaluator:
    def __init__(self, llm: LLMClient | None = None, quality_threshold: float | None = None):
        self.llm = llm or LLMClient()
        self.quality_threshold = quality_threshold if quality_threshold is not None else settings.quality_threshold

    async def evaluate(
        self,
        goal: str,
        plan: str,
        file_changes: list[dict],
        code_context: str,
        test_result: dict,
        lint_result: dict | None = None,
    ) -> EvaluationReport:
        file_changes_text = "\n".join(f"- {c['path']}: {c['summary']}" for c in file_changes) or "(none)"
        user_prompt = EVAL_USER_TEMPLATE.format(
            goal=goal,
            plan=plan or "(no explicit plan recorded)",
            file_changes=file_changes_text,
            code_context=code_context[:15000],
            test_success=test_result.get("success"),
            test_rc=test_result.get("return_code"),
            test_stdout=(test_result.get("stdout") or "")[:3000],
            test_stderr=(test_result.get("stderr") or "")[:1500],
            lint_result=str(lint_result)[:1000] if lint_result else "(not run)",
        )

        raw = await self.llm.complete_json(system=EVAL_SYSTEM_PROMPT, user=user_prompt, max_tokens=2000)

        dimensions = [
            DimensionScore(dimension=d["dimension"], score=float(d["score"]), feedback=d["feedback"])
            for d in raw.get("dimensions", [])
        ]
        if not dimensions:
            # Defensive fallback so a malformed LLM response never crashes the pipeline.
            dimensions = [DimensionScore(dimension=d, score=0.0, feedback="Evaluation parsing failed.")
                          for d in DIMENSIONS]

        overall = round(sum(d.score for d in dimensions) / len(dimensions), 2)

        # Hard override: failing tests cap the overall score regardless of LLM optimism.
        if test_result.get("success") is False:
            overall = min(overall, 4.0)

        critical_issues = raw.get("critical_issues", [])
        passed = overall >= self.quality_threshold and not critical_issues and bool(test_result.get("success"))

        return EvaluationReport(
            overall_score=overall,
            dimensions=dimensions,
            summary=raw.get("summary", ""),
            actionable_feedback=raw.get("actionable_feedback", []),
            passed_threshold=passed,
            critical_issues=critical_issues,
        )
