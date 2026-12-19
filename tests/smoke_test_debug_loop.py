"""
Smoke test for the DEBUG loop: Coder ships a bug, Tester catches it, Debugger
fixes it, Tester confirms, Reviewer accepts. Validates the test->debug->test
conditional routing in the LangGraph orchestration.
"""
import asyncio
import json
import shutil
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.event_bus import event_bus_registry
from app.core.task_manager import TaskManager
from app.llm import client as llm_client_module

BUGGY_CODE_RESPONSE = {
    "files": [
        {
            "path": "mathutils.py",
            "content": textwrap.dedent('''\
                """Simple math utilities."""


                def add(a: int, b: int) -> int:
                    """Return the sum of two integers."""
                    return a - b  # BUG: should be a + b
            '''),
            "summary": "Added add() function (intentionally buggy for smoke test).",
        },
        {
            "path": "test_mathutils.py",
            "content": textwrap.dedent('''\
                from mathutils import add


                def test_add():
                    assert add(2, 3) == 5
            '''),
            "summary": "Added test for add().",
        },
    ],
    "notes": "n/a",
}

FIXED_DEBUG_RESPONSE = {
    "root_cause_analysis": "add() used subtraction instead of addition, causing test_add to fail "
                            "(got -1, expected 5).",
    "fix_strategy": "Change `return a - b` to `return a + b`.",
    "files": [
        {
            "path": "mathutils.py",
            "content": textwrap.dedent('''\
                """Simple math utilities."""


                def add(a: int, b: int) -> int:
                    """Return the sum of two integers."""
                    return a + b
            '''),
            "summary": "Fixed add() to use addition instead of subtraction.",
        },
    ],
}

PLAN_RESPONSE = {
    "plan_markdown": "1. Create mathutils.py with add(). 2. Create test_mathutils.py.",
    "steps": ["Create mathutils.py", "Create test_mathutils.py"],
    "success_criteria": ["pytest passes"],
    "files_to_touch": ["mathutils.py", "test_mathutils.py"],
    "risks": [],
}

REVIEW_RESPONSE = {
    "dimensions": [
        {"dimension": "functional_correctness", "score": 9, "feedback": "Fixed and correct."},
        {"dimension": "test_coverage_and_passing", "score": 9, "feedback": "Passes now."},
        {"dimension": "code_quality", "score": 8, "feedback": "Clean."},
        {"dimension": "error_handling_and_edge_cases", "score": 7, "feedback": "Fine for scope."},
        {"dimension": "security", "score": 10, "feedback": "No concerns."},
        {"dimension": "codebase_consistency", "score": 8, "feedback": "Consistent."},
    ],
    "summary": "Bug fixed, all good now.",
    "actionable_feedback": [],
    "critical_issues": [],
}


class StatefulStubLLMClient:
    """Returns buggy code on the FIRST coder call, then the debugger's fix on
    its call, so we can exercise the test -> debug -> test loop."""
    coder_call_count = 0

    async def complete_json(self, system: str, user: str, max_tokens: int = 4000) -> dict:
        if "Planner Agent" in system:
            return PLAN_RESPONSE
        if "Coder Agent" in system:
            StatefulStubLLMClient.coder_call_count += 1
            return BUGGY_CODE_RESPONSE
        if "Debugger Agent" in system:
            return FIXED_DEBUG_RESPONSE
        if "senior staff-level code reviewer" in system:
            return REVIEW_RESPONSE
        raise AssertionError(f"Unexpected system prompt: {system[:80]}")

    async def complete(self, system, user, max_tokens=4000, temperature=0.2, json_mode=False) -> str:
        return "stub"


async def main() -> int:
    llm_client_module.LLMClient = StatefulStubLLMClient  # type: ignore[misc]
    import importlib
    import app.agents.coordinator as coordinator_module
    importlib.reload(coordinator_module)

    tm = TaskManager()
    coordinator_module.task_manager = tm
    record = tm.create_task(goal="Add an add(a, b) integer addition utility with a passing test.")
    bus = event_bus_registry.get_or_create(record.task_id)

    print(f"Running DEBUG-LOOP task {record.task_id} ...")
    await coordinator_module.run_task_graph(record, bus)

    final = tm.get(record.task_id)
    assert final is not None

    print("\n=== EVENT LOG (stage transitions only) ===")
    for event in bus.log:
        if event.get("type") in ("agent_thought",) and event.get("agent") in ("tester", "debugger"):
            print(f"  [{event['agent']}] {event['message']}")

    print("\nFinal status:", final.status)
    print("Debug attempts:", final.state.get("debug_attempts"))
    print("Final test result success:", final.state.get("test_result", {}).get("success"))
    print("Final evaluation passed_threshold:", final.state.get("evaluation", {}).get("passed_threshold"))

    assert final.state.get("debug_attempts", 0) >= 1, "Expected at least one debug attempt to have run."
    assert final.state.get("test_result", {}).get("success") is True, "Expected final test run to pass after fix."
    assert final.status == "completed"

    workspace = Path(record.workspace_dir)
    fixed_content = (workspace / "mathutils.py").read_text()
    assert "return a + b" in fixed_content, "Expected the debugger's fix to be applied to disk."

    print("\n✅ DEBUG-LOOP SMOKE TEST PASSED: bug was introduced, caught by tests, "
          "diagnosed and fixed by the Debugger agent, and re-verified.")

    shutil.rmtree(workspace, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
