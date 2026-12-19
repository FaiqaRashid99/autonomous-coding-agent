"""
LangGraph state schema shared by all nodes in the orchestration graph.

Using a single TypedDict-like dataclass keeps the graph transitions explicit
and lets every node read/write only the fields it needs.
"""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    task_id: str
    goal: str
    codebase_path: str

    plan: str
    plan_steps: list[str]

    file_changes: list[dict]           # [{path, summary}]
    code_context: str                  # rendered current file contents for review/debug

    test_result: dict
    lint_result: dict
    type_check_result: dict

    evaluation: dict                   # serialized EvaluationReport

    revision_count: int
    debug_attempts: int
    max_revision_cycles: int
    quality_threshold: float

    status: str                        # planning|coding|testing|reviewing|debugging|done|failed|awaiting_feedback
    final_summary: str
    error: str | None

    human_feedback: str | None
    human_feedback_attempted: bool
    awaiting_approval: dict | None      # {command, reason} when a destructive op needs approval

    history: list[dict[str, Any]]       # append-only log of major transitions (for the API/UI)
    _files_to_touch: list[str]          # internal: plan's target file list, carried from plan -> code
