"""
Coordinator + Memory Manager.

Builds and runs the LangGraph orchestration graph that ties Planner -> Coder
-> Tester -> Reviewer -> Debugger together, with revision loops bounded by
`max_revision_cycles` / `max_debug_attempts`, and a human-in-the-loop escape
hatch when the graph can't converge on its own.

Graph shape:

    plan -> code -> test -> [route] -> debug -> test   (bounded loop)
                              |
                              v
                           review -> [route] -> code                (bounded loop, revision)
                              |
                              v
                     await_human_feedback -> code                    (one more guided attempt)
                              |
                              v
                           finalize
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

from langgraph.graph import END, StateGraph

from app.agents.coder import CoderAgent
from app.agents.debugger import DebuggerAgent
from app.agents.planner import PlannerAgent
from app.agents.reviewer import ReviewerAgent
from app.agents.tester import TesterAgent
from app.config import settings
from app.core.approval_gate import ApprovalGate
from app.core.event_bus import TaskEventBus
from app.core.logging_utils import get_logger
from app.core.state import AgentState
from app.core.task_manager import TaskRecord, task_manager
from app.evaluation.evaluator import Evaluator
from app.llm.client import LLMClient
from app.mcp_servers.filesystem_server import FilesystemMCPServer
from app.mcp_servers.memory_server import MemoryMCPServer
from app.mcp_servers.terminal_server import TerminalMCPServer
from app.memory.compression import compress
from app.memory.long_term import LongTermMemory
from app.memory.short_term import ShortTermMemory

logger = get_logger(__name__)

HUMAN_FEEDBACK_TIMEOUT_SECONDS = 3600


class TaskContext:
    """All the wiring (agents, MCP servers, memory, event bus) for one task."""

    def __init__(self, record: TaskRecord, bus: TaskEventBus):
        self.record = record
        self.bus = bus
        self.llm = LLMClient()

        async def emit(event: dict) -> None:
            await bus.publish(event)
            # Keep the public task record's state fresh even mid-node.
            task_manager.update_status(record.task_id, record.status)

        self.emit = emit

        workspace_path = Path(record.workspace_dir).resolve()
        self.fs = FilesystemMCPServer(event_sink=emit, root=workspace_path)

        self.approval_gate: ApprovalGate = record.approval_gate  # type: ignore[assignment]

        async def approval_callback(command: str, reason: str) -> bool:
            await emit({"type": "approval_requested", "command": command, "reason": reason})
            task_manager.update_status(record.task_id, "awaiting_feedback")
            approved = await self.approval_gate.request(reason=f"{reason} (command: {command})")
            await emit({"type": "approval_resolved", "command": command, "approved": approved})
            return approved

        self.terminal = TerminalMCPServer(
            event_sink=emit,
            root=workspace_path,
            approval_callback=approval_callback,
        )

        self.short_term = ShortTermMemory(task_id=record.task_id, goal=record.goal)
        self.long_term = LongTermMemory()
        self.memory = MemoryMCPServer(short_term=self.short_term, long_term=self.long_term, event_sink=emit)

        self.planner = PlannerAgent(self.llm, self.fs, self.terminal, self.memory, emit)
        self.coder = CoderAgent(self.llm, self.fs, self.terminal, self.memory, emit)
        self.tester = TesterAgent(self.llm, self.fs, self.terminal, self.memory, emit)
        self.evaluator = Evaluator(llm=self.llm, quality_threshold=settings.quality_threshold)
        self.reviewer = ReviewerAgent(self.llm, self.fs, self.terminal, self.memory, emit, evaluator=self.evaluator)
        self.debugger = DebuggerAgent(self.llm, self.fs, self.terminal, self.memory, emit)


def _sync_public_state(ctx: TaskContext, state: AgentState) -> None:
    task_manager.update_state(ctx.record.task_id, state)


async def _maybe_compress(ctx: TaskContext) -> None:
    if ctx.short_term.needs_compression():
        await ctx.bus.publish({"type": "memory_compression", "message": "Compressing short-term memory."})
        await compress(ctx.short_term, ctx.llm)


def build_graph(ctx: TaskContext):
    graph = StateGraph(AgentState)

    # ---- nodes -----------------------------------------------------------

    async def node_plan(state: AgentState) -> AgentState:
        state["status"] = "planning"
        _sync_public_state(ctx, state)
        recall = await ctx.memory.call_tool("recall_similar", query=state["goal"], k=5)
        hints = recall.data.get("results", []) if recall.ok else []
        plan_result = await ctx.planner.create_plan(state["goal"], hints)
        state["plan"] = plan_result.get("plan_markdown", "")
        state["plan_steps"] = plan_result.get("steps", [])
        state["_files_to_touch"] = plan_result.get("files_to_touch", [])  # type: ignore[typeddict-item]
        ctx.short_term.record_plan(state["plan"])
        state.setdefault("history", []).append({"stage": "plan", "ts": time.time(),
                                                  "steps": len(state["plan_steps"])})
        _sync_public_state(ctx, state)
        return state

    async def node_code(state: AgentState) -> AgentState:
        state["status"] = "coding"
        _sync_public_state(ctx, state)

        is_revision = bool(state.get("file_changes"))
        if is_revision:
            # Revision path: we already have an implementation, revise based on feedback.
            feedback_parts = []
            evaluation = state.get("evaluation")
            if evaluation:
                feedback_parts.append("REVIEW FEEDBACK:\n" + "\n".join(evaluation.get("actionable_feedback", [])))
                if evaluation.get("critical_issues"):
                    feedback_parts.append("CRITICAL ISSUES:\n" + "\n".join(evaluation["critical_issues"]))
            if state.get("human_feedback"):
                feedback_parts.append("HUMAN FEEDBACK:\n" + state["human_feedback"])
            feedback_text = "\n\n".join(feedback_parts) or "Address remaining test failures."

            changes = await ctx.coder.revise_implementation(
                goal=state["goal"], plan_markdown=state["plan"],
                feedback=feedback_text, current_files=state.get("file_changes", []),
            )
            state["revision_count"] = state.get("revision_count", 0) + 1
        else:
            files_to_touch = state.get("_files_to_touch", [])  # type: ignore[typeddict-item]
            changes = await ctx.coder.implement_plan(state["goal"], state["plan"], files_to_touch)

        for c in changes:
            ctx.short_term.record_file_change(c["path"], c["summary"])
        state["file_changes"] = changes
        state.setdefault("history", []).append({"stage": "code", "ts": time.time(), "files": len(changes)})
        await _maybe_compress(ctx)
        _sync_public_state(ctx, state)
        return state

    async def node_test(state: AgentState) -> AgentState:
        state["status"] = "testing"
        _sync_public_state(ctx, state)
        results = await ctx.tester.run_full_suite()
        state["test_result"] = results["test_result"]
        state["lint_result"] = results["lint_result"]
        state["type_check_result"] = results["type_check_result"]
        ctx.short_term.record_test_result(state["test_result"])
        state.setdefault("history", []).append({
            "stage": "test", "ts": time.time(), "success": state["test_result"].get("success"),
        })
        _sync_public_state(ctx, state)
        return state

    async def node_debug(state: AgentState) -> AgentState:
        state["status"] = "debugging"
        _sync_public_state(ctx, state)
        state["debug_attempts"] = state.get("debug_attempts", 0) + 1

        relevant_files = [c["path"] for c in state.get("file_changes", [])]
        fix = await ctx.debugger.diagnose_and_fix(state["goal"], state["test_result"], relevant_files)

        # Merge debugger's file writes into file_changes summaries.
        touched = {c["path"]: c for c in state.get("file_changes", [])}
        for f in fix["files"]:
            touched[f["path"]] = f
        state["file_changes"] = list(touched.values())

        ctx.short_term.add_note(tag="debug", note=f"{fix['root_cause_analysis'][:200]} -> {fix['fix_strategy'][:200]}")
        state.setdefault("history", []).append({"stage": "debug", "ts": time.time(),
                                                  "attempt": state["debug_attempts"]})
        _sync_public_state(ctx, state)
        return state

    async def node_review(state: AgentState) -> AgentState:
        state["status"] = "reviewing"
        _sync_public_state(ctx, state)
        report = await ctx.reviewer.review(
            goal=state["goal"], plan=state["plan"], file_changes=state.get("file_changes", []),
            test_result=state.get("test_result", {}), lint_result=state.get("lint_result"),
        )
        state["evaluation"] = report.model_dump()
        ctx.short_term.record_review_result(state["evaluation"])
        state.setdefault("history", []).append({
            "stage": "review", "ts": time.time(), "score": report.overall_score, "passed": report.passed_threshold,
        })
        _sync_public_state(ctx, state)
        return state

    async def node_await_human(state: AgentState) -> AgentState:
        state["status"] = "awaiting_feedback"
        _sync_public_state(ctx, state)
        await ctx.bus.publish({
            "type": "human_feedback_requested",
            "message": "Automated revision cycles exhausted without reaching the quality threshold. "
                       "Provide feedback via POST /tasks/{id}/feedback to guide one more revision, "
                       "or the task will finalize with its current best result.",
            "current_score": (state.get("evaluation") or {}).get("overall_score"),
        })

        record = ctx.record
        record.feedback_queue.clear()
        event = asyncio.Event()
        record.human_feedback_event = event  # type: ignore[attr-defined]
        try:
            await asyncio.wait_for(event.wait(), timeout=HUMAN_FEEDBACK_TIMEOUT_SECONDS)
            state["human_feedback"] = "\n".join(record.feedback_queue) if record.feedback_queue else None
        except asyncio.TimeoutError:
            await ctx.bus.publish({"type": "human_feedback_timeout",
                                    "message": "No human feedback received in time; finalizing with best result."})
            state["human_feedback"] = None

        state.setdefault("history", []).append({"stage": "await_human", "ts": time.time(),
                                                  "received_feedback": bool(state.get("human_feedback"))})
        _sync_public_state(ctx, state)
        return state

    async def node_finalize(state: AgentState) -> AgentState:
        evaluation = state.get("evaluation") or {}
        success = bool(evaluation.get("passed_threshold"))
        state["status"] = "completed" if success else "failed"
        state["final_summary"] = (
            f"{'Solution accepted' if success else 'Solution NOT accepted (best effort delivered)'} "
            f"after {state.get('revision_count', 0)} revision cycle(s) and "
            f"{state.get('debug_attempts', 0)} debug attempt(s). "
            f"Final score: {evaluation.get('overall_score', 'N/A')}/10."
        )
        await ctx.bus.publish({"type": "task_finalized", "success": success, "summary": state["final_summary"]})
        await ctx.bus.close()
        _sync_public_state(ctx, state)
        task_manager.update_status(ctx.record.task_id, state["status"])
        return state

    graph.add_node("plan_node", node_plan)
    graph.add_node("code_node", node_code)
    graph.add_node("test_node", node_test)
    graph.add_node("debug_node", node_debug)
    graph.add_node("review_node", node_review)
    graph.add_node("await_human_node", node_await_human)
    graph.add_node("finalize_node", node_finalize)

    # ---- edges -------------------------------------------------------------

    graph.set_entry_point("plan_node")
    graph.add_edge("plan_node", "code_node")
    graph.add_edge("code_node", "test_node")

    def route_after_test(state: AgentState) -> str:
        test_result = state.get("test_result", {})
        if test_result.get("success"):
            return "review_node"
        if state.get("debug_attempts", 0) < settings.max_debug_attempts:
            return "debug_node"
        # Exhausted debug attempts — still send to review so the report reflects reality.
        return "review_node"

    graph.add_conditional_edges("test_node", route_after_test, {"review_node": "review_node", "debug_node": "debug_node"})
    graph.add_edge("debug_node", "test_node")

    def route_after_review(state: AgentState) -> str:
        evaluation = state.get("evaluation", {})
        if evaluation.get("passed_threshold"):
            return "finalize_node"
        if state.get("revision_count", 0) < settings.max_revision_cycles:
            return "code_node"
        if not state.get("human_feedback_attempted"):
            return "await_human_node"
        return "finalize_node"

    graph.add_conditional_edges("review_node", route_after_review,
                                 {"finalize_node": "finalize_node", "code_node": "code_node",
                                  "await_human_node": "await_human_node"})

    def route_after_human(state: AgentState) -> str:
        state["human_feedback_attempted"] = True  # type: ignore[typeddict-item]
        if state.get("human_feedback"):
            return "code_node"
        return "finalize_node"

    graph.add_conditional_edges("await_human_node", route_after_human,
                                 {"code_node": "code_node", "finalize_node": "finalize_node"})
    graph.add_edge("finalize_node", END)

    return graph.compile()


async def run_task_graph(record: TaskRecord, bus: TaskEventBus) -> None:
    """Entry point invoked by the API layer to run a task end-to-end."""
    ctx = TaskContext(record, bus)
    graph = build_graph(ctx)

    initial_state: AgentState = {
        "task_id": record.task_id,
        "goal": record.goal,
        "codebase_path": record.workspace_dir,
        "revision_count": 0,
        "debug_attempts": 0,
        "max_revision_cycles": settings.max_revision_cycles,
        "quality_threshold": settings.quality_threshold,
        "status": "pending",
        "history": [],
        "error": None,
        "human_feedback": None,
        "awaiting_approval": None,
    }

    task_manager.update_status(record.task_id, "running")
    try:
        final_state = await graph.ainvoke(initial_state, config={"recursion_limit": 100})
        task_manager.update_state(record.task_id, final_state)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Task %s failed with an unhandled exception", record.task_id)
        task_manager.update_status(record.task_id, "failed", error=str(exc))
        await bus.publish({"type": "task_error", "message": str(exc)})
        await bus.close()
