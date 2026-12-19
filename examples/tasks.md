# Example Tasks

Three worked examples showing the system end-to-end: a greenfield utility, a bugfix requiring the
debug loop, and a multi-file feature requiring several revision cycles.

---

## Example 1 — Greenfield utility (happy path)

**Request:**
```json
{
  "goal": "Add an is_palindrome(s: str) -> bool function with tests. It should ignore case, spaces, and punctuation (e.g. 'A man, a plan, a canal: Panama' is a palindrome)."
}
```

**Expected agent flow:**
1. **Planner** — empty/minimal workspace, so it plans a clean implementation: create
   `palindrome.py` with `is_palindrome`, create `test_palindrome.py` with several cases (simple
   word, phrase with punctuation/case, empty string, single character).
2. **Coder** — writes both files in one pass.
3. **Tester** — runs `pytest`; all cases pass on the first attempt (simple, well-specified logic).
4. **Reviewer** — scores across all six dimensions; likely 8–9/10 (clean, correct, tested,
   no security surface). `passed_threshold: true`.
5. **Coordinator** — finalizes as `completed` after 0 revision cycles, 0 debug attempts.

**What to check in the response:** `state.evaluation.overall_score >= 7.5`,
`state.test_result.success == true`, and `palindrome.py` / `test_palindrome.py` exist under the
task's `workspace_dir`.

---

## Example 2 — Bugfix requiring the debug loop

**Request (seed an existing buggy file via `files`):**
```json
{
  "goal": "Fix the bug in calculate_discount() — it should apply the discount percentage correctly, and 100% discount should result in a price of exactly 0.",
  "files": {
    "pricing.py": "def calculate_discount(price: float, percent: float) -> float:\n    return price - percent\n",
    "test_pricing.py": "from pricing import calculate_discount\n\n\ndef test_basic_discount():\n    assert calculate_discount(100, 10) == 90\n\n\ndef test_full_discount():\n    assert calculate_discount(100, 100) == 0\n"
  }
}
```

**Expected agent flow:**
1. **Planner** — reads the existing files, identifies `calculate_discount` treats `percent` as a
   flat subtraction instead of a percentage; plans a targeted fix plus verification against the
   existing tests.
2. **Coder** — (if the plan calls for a rewrite) may apply an initial fix attempt.
3. **Tester** — runs `pytest`; suppose the first fix still has an off-by-scale error
   (e.g. forgets to divide by 100) — `test_basic_discount` fails.
4. **Debugger** — reads the failing traceback + `pricing.py`, diagnoses the root cause
   (percentage not converted to a fraction), and ships `price * (1 - percent / 100)`.
5. **Tester** (re-run) — both tests pass.
6. **Reviewer** — accepts; notes the fix is minimal and correct.
7. **Coordinator** — finalizes as `completed` with `debug_attempts: 1`.

**What to check:** `state.debug_attempts >= 1`, final `state.test_result.success == true`, and the
event stream (`GET /tasks/{id}/stream` or the replayed log) shows an `agent_thought` from
`debugger` containing a root-cause analysis before the final passing test run.

---

## Example 3 — Multi-file feature requiring revision cycles

**Request:**
```json
{
  "goal": "Add a simple in-memory rate limiter class RateLimiter(max_calls, window_seconds) with an allow(key: str) -> bool method, full test coverage including concurrent keys, and docstrings on all public methods."
}
```

**Expected agent flow:**
1. **Planner** — plans `rate_limiter.py` (the class) and `test_rate_limiter.py` (tests covering:
   under limit, at limit, window expiry, independent keys).
2. **Coder** — implements a first pass.
3. **Tester** — tests pass, but...
4. **Reviewer** — flags a real quality issue even though tests pass, e.g. "no docstring on
   `allow()`" and "not thread-safe despite being usable across concurrent keys" →
   `overall_score` below `QUALITY_THRESHOLD` (e.g. 6.8/10), `passed_threshold: false`,
   `actionable_feedback: ["Add a docstring to allow()", "Consider a lock for thread safety"]`.
5. **Coordinator** routes back to **Coder** with that feedback (`revision_count: 1`).
6. **Coder** — revises: adds docstrings, adds a `threading.Lock`.
7. **Tester** — re-runs, still passing.
8. **Reviewer** — re-scores, now 8.5/10, `passed_threshold: true`.
9. **Coordinator** — finalizes as `completed` with `revision_count: 1`.

**What if it never converges?** If `revision_count` reaches `MAX_REVISION_CYCLES` without passing,
the task status becomes `awaiting_feedback` and an event `human_feedback_requested` is published.
At that point:
```bash
curl -X POST http://localhost:8000/tasks/<id>/feedback \
  -H "X-API-Key: change-me-dev-key" -H "Content-Type: application/json" \
  -d '{"feedback": "Thread safety is not required for this use case — just fix the docstrings and accept."}'
```
The Coordinator takes this feedback into one more Coder revision, then finalizes regardless of
outcome (`completed` if it now passes, `failed` with the best-effort result otherwise — either way
`state.final_summary` explains what happened).

---

## Notes for all examples

- Every step above is fully observable via `GET /tasks/{id}/stream` (or the replayed log for
  clients that connect late) — you will see `tool_call`/`tool_result` events for every file
  read/write and every `pytest`/`ruff`/`mypy` invocation, plus `agent_thought` events narrating
  each agent's reasoning.
- If the Coder or Debugger ever needs to run a destructive command (e.g. `git reset --hard` to
  discard a bad attempt), the graph pauses with `approval_requested` and status
  `awaiting_feedback` until you `POST /tasks/{id}/feedback` with `approve_pending_action`.
