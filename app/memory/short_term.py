"""
Short-term memory: the full working context for a single task.

Holds the goal, plan, file changes, test results, review feedback, and free
-form notes agents leave for each other. When the rendered context grows
past `settings.short_term_max_tokens` (approximated via char count), it is
compressed via `app.memory.compression.compress`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.config import settings


@dataclass
class NoteEntry:
    tag: str
    note: str
    ts: float = field(default_factory=time.time)


class ShortTermMemory:
    def __init__(self, task_id: str, goal: str):
        self.task_id = task_id
        self.goal = goal
        self.plan: str = ""
        self.file_changes: list[dict] = []       # [{path, diff_summary}]
        self.test_results: list[dict] = []
        self.review_results: list[dict] = []
        self.notes: list[NoteEntry] = []
        self.compressed_summary: str | None = None

    def add_note(self, tag: str, note: str) -> None:
        self.notes.append(NoteEntry(tag=tag, note=note))

    def record_plan(self, plan: str) -> None:
        self.plan = plan

    def record_file_change(self, path: str, summary: str) -> None:
        self.file_changes.append({"path": path, "summary": summary})

    def record_test_result(self, result: dict) -> None:
        self.test_results.append(result)

    def record_review_result(self, result: dict) -> None:
        self.review_results.append(result)

    def render(self) -> str:
        """Render the full short-term context as text for LLM consumption."""
        parts = [f"GOAL: {self.goal}"]
        if self.compressed_summary:
            parts.append(f"\n[COMPRESSED HISTORY SUMMARY]\n{self.compressed_summary}")
        if self.plan:
            parts.append(f"\nCURRENT PLAN:\n{self.plan}")
        if self.file_changes:
            changes = "\n".join(f"- {c['path']}: {c['summary']}" for c in self.file_changes[-20:])
            parts.append(f"\nRECENT FILE CHANGES:\n{changes}")
        if self.test_results:
            latest = self.test_results[-1]
            parts.append(f"\nLATEST TEST RESULT: success={latest.get('success')} "
                          f"rc={latest.get('return_code')}\n{latest.get('stdout', '')[:1500]}")
        if self.review_results:
            latest = self.review_results[-1]
            parts.append(f"\nLATEST REVIEW SCORE: {latest.get('overall_score')}\n"
                          f"Feedback: {latest.get('summary', '')[:1500]}")
        if self.notes:
            recent_notes = "\n".join(f"- [{n.tag}] {n.note}" for n in self.notes[-15:])
            parts.append(f"\nAGENT NOTES:\n{recent_notes}")
        return "\n".join(parts)

    def approx_token_count(self) -> int:
        return len(self.render()) // 4  # rough heuristic: ~4 chars/token

    def _approx_raw_size(self) -> int:
        """Unlike `render()`, this considers the FULL accumulated history (not just the
        truncated 'recent N' windows shown to the LLM), so compression correctly triggers
        once raw history grows large even before it would show up in the rendered view."""
        notes_len = sum(len(n.note) for n in self.notes)
        changes_len = sum(len(c["summary"]) for c in self.file_changes)
        tests_len = sum(len(str(t)) for t in self.test_results)
        reviews_len = sum(len(str(r)) for r in self.review_results)
        return len(self.goal) + len(self.plan) + notes_len + changes_len + tests_len + reviews_len

    def needs_compression(self) -> bool:
        total_chars = self._approx_raw_size() + len(self.compressed_summary or "")
        return (total_chars // 4) > settings.short_term_max_tokens
