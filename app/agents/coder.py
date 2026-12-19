"""
Coder Agent.

Implements (or revises) the plan by writing/editing files through the
Filesystem MCP server. Operates one file at a time so every write is
individually validated, logged, and attributable in the event stream.
"""
from __future__ import annotations

from app.agents.base import BaseAgent

SYSTEM_PROMPT = """You are the Coder Agent in a multi-agent autonomous coding system.
You implement an approved plan by producing complete file contents for each file that
needs to be created or modified.

Respond with ONLY valid JSON of this shape:
{
  "files": [
    {"path": "<relative path>", "content": "<FULL file content after your change>",
     "summary": "<one-line summary of what changed and why>"}
  ],
  "notes": "<any important implementation notes, assumptions, or TODOs>"
}

Guidelines:
- Always output the COMPLETE content of each file you touch, not a diff/patch.
- Match the existing codebase's style, naming conventions, and structure.
- Write real, working code — include imports, handle errors, add docstrings for public functions.
- Include or update tests when the plan calls for new behavior.
- Keep changes minimal and focused on the plan; do not refactor unrelated code.
"""

REVISION_SYSTEM_PROMPT = """You are the Coder Agent revising a previous implementation based on
reviewer feedback and/or test failures. Produce corrected COMPLETE file contents.

Respond with ONLY valid JSON of this shape:
{
  "files": [
    {"path": "<relative path>", "content": "<FULL corrected file content>",
     "summary": "<what you fixed and why>"}
  ],
  "notes": "<explanation of the fix>"
}
"""


class CoderAgent(BaseAgent):
    role = "coder"

    async def implement_plan(self, goal: str, plan_markdown: str, files_to_touch: list[str]) -> list[dict]:
        await self.think(f"Implementing plan across {len(files_to_touch)} target file(s).")

        existing_contents = []
        for path in files_to_touch:
            read = await self.fs.call_tool("read_file", path=path)
            if read.ok:
                existing_contents.append(f"### EXISTING {path}\n{read.data['content']}")

        user_prompt = f"""GOAL:
{goal}

APPROVED PLAN:
{plan_markdown}

TARGET FILES:
{files_to_touch}

EXISTING CONTENTS OF TARGET FILES (if any):
{chr(10).join(existing_contents) if existing_contents else '(all new files)'}

Implement the plan now."""

        result = await self.llm.complete_json(system=SYSTEM_PROMPT, user=user_prompt, max_tokens=8000)
        return await self._apply_files(result.get("files", []))

    async def revise_implementation(
        self, goal: str, plan_markdown: str, feedback: str, current_files: list[dict]
    ) -> list[dict]:
        await self.think("Revising implementation based on feedback/test failures.")

        current_contents = []
        for f in current_files:
            read = await self.fs.call_tool("read_file", path=f["path"])
            if read.ok:
                current_contents.append(f"### CURRENT {f['path']}\n{read.data['content']}")

        user_prompt = f"""GOAL:
{goal}

PLAN:
{plan_markdown}

FEEDBACK / FAILURES TO FIX:
{feedback}

CURRENT FILE CONTENTS:
{chr(10).join(current_contents)}

Produce the corrected files now."""

        result = await self.llm.complete_json(system=REVISION_SYSTEM_PROMPT, user=user_prompt, max_tokens=8000)
        return await self._apply_files(result.get("files", []))

    async def _apply_files(self, files: list[dict]) -> list[dict]:
        applied = []
        for f in files:
            path, content, summary = f["path"], f["content"], f.get("summary", "")
            write_result = await self.fs.call_tool("write_file", path=path, content=content)
            if write_result.ok:
                await self.think(f"Wrote {path}: {summary}")
                applied.append({"path": path, "summary": summary})
            else:
                await self.error(f"Failed to write {path}: {write_result.error}")
        return applied
