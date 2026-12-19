"""
Planner Agent.

Analyzes the target codebase (via the Filesystem MCP server) and produces a
detailed, step-by-step implementation plan with explicit success criteria.
Also consults long-term memory for relevant past patterns/decisions before
planning.
"""
from __future__ import annotations

from app.agents.base import BaseAgent

SYSTEM_PROMPT = """You are the Planner Agent in a multi-agent autonomous coding system.
Your job is to turn a high-level goal plus a snapshot of an existing codebase into a
precise, actionable implementation plan.

Respond with ONLY valid JSON of this shape:
{
  "plan_markdown": "<full plan as markdown, including numbered steps>",
  "steps": ["<short imperative step 1>", "<short imperative step 2>", ...],
  "success_criteria": ["<measurable criterion 1>", "..."],
  "files_to_touch": ["<relative file path>", "..."],
  "risks": ["<potential risk or ambiguity>", "..."]
}

Guidelines:
- Steps must be concrete and ordered (e.g. "Add `validate_email` function to utils/validation.py",
  not "Improve validation").
- success_criteria must be objectively checkable (tests pass, specific behavior demonstrated, etc).
- If the codebase is empty/minimal, plan for a clean, well-structured implementation from scratch.
- Prefer minimal, surgical changes consistent with existing code style over large rewrites.
"""


class PlannerAgent(BaseAgent):
    role = "planner"

    async def create_plan(self, goal: str, memory_hints: list[dict]) -> dict:
        await self.think(f"Analyzing codebase and goal: {goal!r}")

        listing = await self.fs.call_tool("list_dir", path=".", recursive=True)
        file_list = listing.data.get("entries", []) if listing.ok else []

        # Sample a handful of existing files (small ones) to understand style/conventions.
        samples = []
        for entry in file_list:
            if entry.endswith("/") or len(samples) >= 6:
                continue
            if entry.split(".")[-1] not in {"py", "md", "toml", "cfg", "txt", "json"}:
                continue
            read = await self.fs.call_tool("read_file", path=entry)
            if read.ok and len(read.data["content"]) < 4000:
                samples.append(f"### {entry}\n{read.data['content']}")

        hints_text = "\n".join(f"- {h['text'][:300]}" for h in memory_hints) or "(no relevant prior knowledge)"

        user_prompt = f"""GOAL:
{goal}

EXISTING FILE LIST:
{file_list if file_list else '(empty / new project)'}

SAMPLE EXISTING FILE CONTENTS:
{chr(10).join(samples) if samples else '(none available)'}

RELEVANT KNOWLEDGE FROM PAST PROJECTS/LONG-TERM MEMORY:
{hints_text}

Produce the implementation plan now."""

        result = await self.llm.complete_json(system=SYSTEM_PROMPT, user=user_prompt, max_tokens=3000)
        await self.think(f"Plan created with {len(result.get('steps', []))} steps, "
                          f"touching {len(result.get('files_to_touch', []))} files.")
        await self.memory.call_tool(
            "add_short_term_note", note=f"Plan created: {result.get('plan_markdown', '')[:200]}...", tag="plan"
        )
        return result
