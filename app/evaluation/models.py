from __future__ import annotations

from pydantic import BaseModel, Field


class DimensionScore(BaseModel):
    dimension: str
    score: float = Field(ge=0, le=10)
    feedback: str


class EvaluationReport(BaseModel):
    overall_score: float = Field(ge=0, le=10)
    dimensions: list[DimensionScore]
    summary: str
    actionable_feedback: list[str]
    passed_threshold: bool
    critical_issues: list[str] = Field(default_factory=list)

    def to_prompt_text(self) -> str:
        dim_text = "\n".join(f"- {d.dimension}: {d.score}/10 — {d.feedback}" for d in self.dimensions)
        actions = "\n".join(f"- {a}" for a in self.actionable_feedback)
        crit = "\n".join(f"- {c}" for c in self.critical_issues) or "None"
        return (
            f"OVERALL SCORE: {self.overall_score}/10 (threshold pass: {self.passed_threshold})\n"
            f"SUMMARY: {self.summary}\n\nDIMENSION SCORES:\n{dim_text}\n\n"
            f"CRITICAL ISSUES:\n{crit}\n\nACTIONABLE FEEDBACK:\n{actions}"
        )
