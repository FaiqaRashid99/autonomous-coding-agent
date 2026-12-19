"""
Debugger Agent.

Specializes in diagnosing test failures / runtime errors: it reads the
failing test output plus relevant source files, forms a root-cause
hypothesis, and produces a targeted fix (delegating the actual file writes
through the same apply-files flow the Coder uses, so all writes are
uniformly validated and logged).
"""
from __future__ import annotations

from app.agents.base import BaseAgent

SYSTEM_PROMPT = """You are the Debugger Agent in a multi-agent autonomous coding system.
You specialize in root-causing test failures and runtime errors from raw output, then
producing a precise, minimal fix.

Respond with ONLY valid JSON of this shape:
{
  "root_cause_analysis": "<your diagnosis of why the failure is happening>",
  "fix_strategy": "<what you are going to change and why it fixes the root cause>",
  "files": [
    {"path": "<relative path>", "content": "<FULL corrected file content>",
     "summary": "<what changed>"}
  ]
}

Guidelines:
- Read the traceback/error output carefully; do not guess without evidence.
- Fix the root cause, not just the symptom (e.g. don't just silence exceptions).
- Prefer the smallest change that fixes the failure while keeping tests meaningful.
- If tests themselves are wrong (testing the wrong behavior vs. the stated goal), say so explicitly
  in root_cause_analysis and fix the test AND the code as appropriate.
"""


class DebuggerAgent(BaseAgent):
    role = "debugger"

    async def diagnose_and_fix(self, goal: str, test_result: dict, relevant_files: list[str]) -> dict:
        await self.think("Diagnosing test failure.")

        contents = []
        for path in relevant_files:
            read = await self.fs.call_tool("read_file", path=path)
            if read.ok:
                contents.append(f"### {path}\n{read.data['content']}")

        # Pull related past pitfalls from long-term memory to avoid repeating mistakes.
        recall = await self.memory.call_tool("recall_similar", query=test_result.get("stderr", "")[:300],
                                              k=3, category="pitfall")
        past_pitfalls = recall.data.get("results", []) if recall.ok else []
        pitfalls_text = "\n".join(f"- {p['text'][:300]}" for p in past_pitfalls) or "(none found)"

        user_prompt = f"""GOAL:
{goal}

TEST OUTPUT (stdout):
{(test_result.get('stdout') or '')[:4000]}

TEST OUTPUT (stderr):
{(test_result.get('stderr') or '')[:2000]}

RETURN CODE: {test_result.get('return_code')}

RELEVANT SOURCE FILES:
{chr(10).join(contents)}

SIMILAR PAST PITFALLS FROM LONG-TERM MEMORY:
{pitfalls_text}

Diagnose and fix this now."""

        result = await self.llm.complete_json(system=SYSTEM_PROMPT, user=user_prompt, max_tokens=6000)

        await self.think(f"Root cause: {result.get('root_cause_analysis', '')[:300]}")

        applied = []
        for f in result.get("files", []):
            write_result = await self.fs.call_tool("write_file", path=f["path"], content=f["content"])
            if write_result.ok:
                applied.append({"path": f["path"], "summary": f.get("summary", "")})
                await self.think(f"Applied fix to {f['path']}: {f.get('summary', '')}")

        await self.memory.call_tool(
            "remember_decision",
            text=f"Bug: {result.get('root_cause_analysis', '')[:400]} | Fix: {result.get('fix_strategy', '')[:400]}",
            category="pitfall",
        )

        return {"root_cause_analysis": result.get("root_cause_analysis", ""),
                "fix_strategy": result.get("fix_strategy", ""), "files": applied}
