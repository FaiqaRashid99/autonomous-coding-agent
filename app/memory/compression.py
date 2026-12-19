"""
Context compression: summarizes accumulated short-term memory (old file
changes, old test/review cycles, old notes) into a compact summary so the
context sent to the LLM stays bounded across many revision cycles.
"""
from __future__ import annotations

from app.llm.client import LLMClient
from app.memory.short_term import ShortTermMemory

COMPRESSION_PROMPT = """You are compressing the working memory of an autonomous coding agent.

Summarize the following task history into a dense, factual summary (max ~300 words) that preserves:
- Key decisions made and why
- Files that were changed and what changed
- Test/lint failures encountered and how (if) they were fixed
- Review feedback that was acted on
- Any constraints or gotchas discovered about this codebase

Do not include pleasantries. Output only the summary.

--- HISTORY TO COMPRESS ---
{history}
--- END HISTORY ---
"""


async def compress(memory: ShortTermMemory, llm: LLMClient) -> None:
    """Compress older entries of `memory` into `memory.compressed_summary`,
    then trim the raw lists to keep only recent entries."""
    history_text = memory.render()
    prompt = COMPRESSION_PROMPT.format(history=history_text[:20000])
    summary = await llm.complete(
        system="You compress agent working memory into faithful, dense summaries.",
        user=prompt,
        max_tokens=600,
    )

    if memory.compressed_summary:
        memory.compressed_summary = memory.compressed_summary + "\n\n" + summary.strip()
    else:
        memory.compressed_summary = summary.strip()

    # Trim raw histories, keeping only the most recent few entries — the rest
    # is now captured in compressed_summary.
    memory.file_changes = memory.file_changes[-5:]
    memory.test_results = memory.test_results[-2:]
    memory.review_results = memory.review_results[-2:]
    memory.notes = memory.notes[-5:]
