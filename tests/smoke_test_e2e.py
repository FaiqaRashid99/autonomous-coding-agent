"""
End-to-end smoke test: runs the full Planner -> Coder -> Tester -> Reviewer
graph with a stubbed LLMClient (no network/API key required) against a real
sandboxed workspace, using real filesystem + terminal MCP servers and a real
pytest subprocess run.

This validates the orchestration wiring itself (state transitions, revision
loop, tool-call plumbing) independent of any specific model's output quality.
"""
import asyncio
import json
import shutil
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.coordinator import run_task_graph
from app.core.event_bus import event_bus_registry
from app.core.task_manager import TaskManager
from app.llm import client as llm_client_module


# ---- Canned LLM responses, keyed by which agent/stage is asking ----------

PLAN_RESPONSE = {
    "plan_markdown": "1. Create `mathutils.py` with an `add(a, b)` function.\n"
                     "2. Create `test_mathutils.py` with a passing test for `add`.",
    "steps": ["Create mathutils.py with add()", "Create test_mathutils.py"],
    "success_criteria": ["pytest passes"],
    "files_to_touch": ["mathutils.py", "test_mathutils.py"],
    "risks": [],
}

CODE_RESPONSE = {
    "files": [
        {
            "path": "mathutils.py",
            "content": textwrap.dedent('''\
                """Simple math utilities."""


                def add(a: int, b: int) -> int:
                    """Return the sum of two integers."""
                    return a + b
            '''),
            "summary": "Added add() function.",
        },
        {
            "path": "test_mathutils.py",
            "content": textwrap.dedent('''\
                from mathutils import add


                def test_add():
                    assert add(2, 3) == 5
            '''),
            "summary": "Added passing test for add().",
        },
    ],
    "notes": "Straightforward implementation.",
}

REVIEW_RESPONSE = {
    "dimensions": [
        {"dimension": "functional_correctness", "score": 9, "feedback": "add() works as intended."},
        {"dimension": "test_coverage_and_passing", "score": 9, "feedback": "Test passes and covers the basic case."},
        {"dimension": "code_quality", "score": 8, "feedback": "Clean, small, well-named."},
        {"dimension": "error_handling_and_edge_cases", "score": 7, "feedback": "No type validation, acceptable for scope."},
        {"dimension": "security", "score": 10, "feedback": "No security concerns for this scope."},
        {"dimension": "codebase_consistency", "score": 8, "feedback": "Consistent with a fresh project."},
    ],
    "summary": "Solid, minimal implementation that satisfies the stated goal.",
    "actionable_feedback": [],
    "critical_issues": [],
}


class StubLLMClient:
    """Drop-in replacement for LLMClient that returns canned, deterministic
    responses based on prompt content, so the graph can run without any
    network calls or API keys."""

    async def complete_json(self, system: str, user: str, max_tokens: int = 4000) -> dict:
        if "Planner Agent" in system:
            return PLAN_RESPONSE
        if "Coder Agent" in system:
            return CODE_RESPONSE
        if "senior staff-level code reviewer" in system:
            return REVIEW_RESPONSE
        if "Debugger Agent" in system:
            return {"root_cause_analysis": "n/a", "fix_strategy": "n/a", "files": []}
        raise AssertionError(f"Unexpected system prompt in stub: {system[:80]}")

    async def complete(self, system: str, user: str, max_tokens: int = 4000,
                        temperature: float = 0.2, json_mode: bool = False) -> str:
        return "stub"


async def main() -> int:
    # Monkeypatch the LLMClient used by the coordinator/agents to the stub.
    llm_client_module.LLMClient = StubLLMClient  # type: ignore[misc]
    import importlib

    import app.agents.coordinator as coordinator_module
    importlib.reload(coordinator_module)

    tm = TaskManager()
    record = tm.create_task(goal="Add an add(a, b) integer addition utility with a passing test.")
    bus = event_bus_registry.get_or_create(record.task_id)

    # Patch task_manager references inside the coordinator module to our local instance.
    coordinator_module.task_manager = tm

    print(f"Running task {record.task_id} in workspace {record.workspace_dir} ...")
    await coordinator_module.run_task_graph(record, bus)

    final = tm.get(record.task_id)
    assert final is not None
    print("\n=== FINAL TASK RECORD ===")
    print(json.dumps(final.to_public_dict(), indent=2, default=str))

    assert final.status == "completed", f"Expected status=completed, got {final.status}"
    assert final.state.get("evaluation", {}).get("passed_threshold") is True

    workspace = Path(record.workspace_dir)
    assert (workspace / "mathutils.py").exists()
    assert (workspace / "test_mathutils.py").exists()
    print("\n✅ SMOKE TEST PASSED: end-to-end graph completed and produced expected files.")

    shutil.rmtree(workspace, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
