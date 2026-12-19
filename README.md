# Multi-Agent Autonomous Coding Agent

A production-grade multi-agent system that takes a high-level software engineering goal and
autonomously **plans, implements, tests, reviews, and improves** code until it reaches a
configurable quality bar — orchestrated with **LangGraph**, exposed through a **FastAPI**
backend, and grounded in sandboxed **MCP-style tool servers**.

```
Goal ──► Planner ──► Coder ──► Tester ──► Reviewer ──► accepted? ──► Done
                        ▲          │           │
                        │          ▼           │ no (revise)
                        └───── Debugger ◄───────┘
                          (on test failure)
```

---

## 1. Architecture

### 1.1 Agents

| Agent | Responsibility |
|---|---|
| **Planner** | Reads the target codebase (via the Filesystem MCP server), consults long-term memory for relevant past patterns, and produces a structured, step-by-step implementation plan with measurable success criteria. |
| **Coder** | Implements (or revises) the plan by writing complete file contents through the Filesystem MCP server. |
| **Tester** | Runs `pytest`, `ruff`, and `mypy` through the Terminal MCP server and returns structured pass/fail data. |
| **Reviewer / Critic** | Runs the multi-dimensional `Evaluator` over the current solution and decides accept / revise. |
| **Debugger** | Specializes in root-causing test failures from raw output and shipping a targeted fix. |
| **Coordinator** | The LangGraph graph itself — orchestrates all of the above with bounded revision/debug loops, drives short/long-term memory, and exposes a human-in-the-loop escape hatch. |

### 1.2 Orchestration graph (LangGraph)

```
plan_node → code_node → test_node ─┬─(pass)─→ review_node ─┬─(score ≥ threshold)─→ finalize_node
                 ▲                  │                        │
                 │                  └─(fail, attempts left)─→ debug_node → test_node
                 │                                            │
                 └────────────(revise, cycles left)◄──────────┤
                                                                │
                                          (cycles exhausted)────┴─→ await_human_node ─┬─(feedback)──→ code_node
                                                                                        └─(none/timeout)→ finalize_node
```

- `max_debug_attempts` bounds the test→debug→test loop (default: 3).
- `max_revision_cycles` bounds the review→code→test→review loop (default: 4).
- When revision cycles are exhausted without passing, the graph pauses at `await_human_node` and
  waits for `POST /tasks/{id}/feedback` (up to 1 hour) before making one more guided attempt.
- Every node updates the task's public state and publishes events to the task's SSE stream.

### 1.3 MCP-style tool servers

All agent actions on the filesystem or shell go through one of three sandboxed tool servers,
all sharing a common `MCPServer` base class (uniform rate limiting, structured error handling,
and observability):

| Server | Tools | Safety controls |
|---|---|---|
| **Filesystem** | `read_file`, `write_file`, `append_file`, `list_dir`, `search_files`, `delete_file`, `file_exists` | Every path is resolved and validated against a jailed workspace root (blocks `../` traversal and symlink escapes); file size cap; `delete_file` flagged `requires_approval`. |
| **Terminal** | `run_command`, `run_tests`, `run_lint`, `run_type_check` | Command allowlist (first token must be in `settings.allowed_commands`); destructive-pattern denylist (`rm`, `git push`, `sudo`, ...) routes to human approval instead of executing; shell metacharacters (`&&`, `;`, `` ` ``, `$(`, ...) rejected outright; hard timeout; output size cap. |
| **Memory** | `remember_decision`, `recall_similar`, `get_short_term_context`, `add_short_term_note` | Thin wrapper over short-term/long-term memory — no direct disk/shell access. |

Rate limiting is a sliding-window limiter keyed per `server:tool`, so a runaway agent loop can't
hammer the filesystem or spawn unbounded subprocesses.

### 1.4 Memory architecture

- **Short-term** (`app/memory/short_term.py`): the full working context for the current task —
  goal, plan, file changes, test/review history, and free-form agent notes. Automatically
  compressed via an LLM summarization pass (`app/memory/compression.py`) once the accumulated
  history crosses `short_term_max_tokens`, keeping context bounded across many revision cycles.
- **Long-term** (`app/memory/long_term.py`): a persistent ChromaDB vector store of accepted
  solution patterns and known pitfalls, queried by the Planner (for relevant prior art) and the
  Debugger (for similar past bugs). **Gracefully degrades** to an in-memory keyword-overlap store
  if ChromaDB/its embedding model is unavailable (e.g. no network access) — the system keeps
  running with reduced (but functional) recall quality rather than crashing.

### 1.5 Evaluation pipeline

The Reviewer scores every candidate solution across six dimensions using the LLM as a structured
judge (`app/evaluation/evaluator.py`):

1. Functional correctness
2. Test coverage & passing status
3. Code quality (readability, structure, naming, modularity)
4. Error handling & edge cases
5. Security best practices
6. Consistency with existing codebase style

Objective signal overrides subjective scoring: **if tests fail, the overall score is hard-capped
at 4.0/10 regardless of how well-written the code looks**, and the solution is only marked
`passed_threshold` when the score clears `quality_threshold` **and** there are no reported
critical issues **and** tests are passing. Every evaluation is logged to the task's event stream.

### 1.6 Safety layers

- **Sandboxed workspace**: every task gets an isolated directory under `WORKSPACE_ROOT`; all
  filesystem/terminal operations are jailed to it via `safety/policies.py`.
- **Command allowlisting**: only an explicit set of binaries (`pytest`, `ruff`, `mypy`, `git`,
  `python`, `npm`, ...) can be invoked; everything else is rejected before it ever reaches a shell.
- **Destructive-command interception**: `rm`, `git push`, `git reset --hard`, `sudo`, `mv`, etc.
  never execute automatically — they're routed to a human-in-the-loop approval gate
  (`app/core/approval_gate.py`) that pauses the graph until `POST /tasks/{id}/feedback` approves
  or rejects.
- **Bounded loops**: `max_revision_cycles` / `max_debug_attempts` prevent runaway autonomous
  execution; both are configurable per-deployment via environment variables.
- **Full observability**: every agent thought, tool call, tool result, test run, and evaluation
  is published to a per-task event bus (`app/core/event_bus.py`) and streamed live over SSE — the
  event log doubles as a persistent audit trail even without an active subscriber.

---

## 2. Project structure

```
autonomous-coding-agent/
├── app/
│   ├── main.py                  # FastAPI entry point
│   ├── config.py                # Centralized settings (env-driven)
│   ├── static/
│   │   └── index.html            # Dashboard UI (served at /app)
│   ├── api/
│   │   ├── models.py            # Pydantic request/response schemas
│   │   ├── auth.py               # API key dependency
│   │   ├── routes_tasks.py       # POST/GET /tasks, feedback
│   │   └── routes_stream.py      # SSE streaming endpoint
│   ├── agents/
│   │   ├── base.py
│   │   ├── planner.py
│   │   ├── coder.py
│   │   ├── tester.py
│   │   ├── reviewer.py
│   │   ├── debugger.py
│   │   └── coordinator.py        # LangGraph graph construction + execution
│   ├── mcp_servers/
│   │   ├── base.py                # Shared MCPServer base class
│   │   ├── filesystem_server.py
│   │   ├── terminal_server.py
│   │   └── memory_server.py
│   ├── memory/
│   │   ├── short_term.py
│   │   ├── long_term.py           # ChromaDB-backed, with keyword fallback
│   │   └── compression.py
│   ├── evaluation/
│   │   ├── models.py
│   │   └── evaluator.py           # Multi-dimensional evaluation pipeline
│   ├── llm/
│   │   └── client.py               # Unified Anthropic/OpenAI/Ollama client
│   ├── safety/
│   │   ├── policies.py             # Path + command validation
│   │   └── rate_limiter.py
│   └── core/
│       ├── state.py                # LangGraph state schema
│       ├── task_manager.py         # Task lifecycle + background execution
│       ├── event_bus.py            # Per-task SSE event bus
│       ├── approval_gate.py        # Human-in-the-loop approval primitive
│       └── logging_utils.py
├── examples/
│   ├── example_requests.py         # Runnable Python examples against a live server
│   └── tasks.md                    # 3 worked example tasks + expected behavior
├── tests/
│   ├── test_mcp_filesystem.py
│   ├── test_mcp_terminal.py
│   ├── test_mcp_memory.py
│   ├── smoke_test_e2e.py           # Full graph run with a stubbed LLM (happy path)
│   └── smoke_test_debug_loop.py    # Full graph run exercising the debug loop
├── requirements.txt
├── pytest.ini
└── .env.example
```

---

## 3. Running it

### 3.1 Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env: set ANTHROPIC_API_KEY (or OPENAI_API_KEY / OLLAMA_*), and a real API_KEY
```

### 3.2 Start the API

```bash
uvicorn app.main:app --reload --port 8000
```

Interactive API docs: `http://localhost:8000/docs`

### 3.3 Use the dashboard

A single-page dashboard is served at `http://localhost:8000/app` — a "mission control" style UI
for creating tasks, watching each agent's pipeline stage progress live (via the SSE stream),
reviewing evaluation scores, and responding to human-in-the-loop approval/feedback requests,
without needing curl or Swagger.

On first load, enter your `API_KEY` (from `.env`) into the "x-api-key" field in the top bar — it's
saved to your browser's local storage so you only need to do this once per browser.

### 3.4 Run tests

```bash
pytest tests/ -v                        # unit tests for the MCP servers (no API key needed)
python tests/smoke_test_e2e.py          # full graph, stubbed LLM, happy path
python tests/smoke_test_debug_loop.py   # full graph, stubbed LLM, exercises the debug loop
```

All of the above run with **no LLM API key and no network access** — they use a stubbed
`LLMClient` so the orchestration wiring itself can be validated independent of any model.

---

## 4. API reference

All endpoints (except `/`, `/health`, `/docs`) require the header `X-API-Key: <your key>` unless
`REQUIRE_API_KEY=false`.

### `POST /tasks` — start a new coding task

```bash
curl -X POST http://localhost:8000/tasks \
  -H "X-API-Key: change-me-dev-key" \
  -H "Content-Type: application/json" \
  -d '{
    "goal": "Add an is_palindrome(s: str) -> bool function with tests, handling case and punctuation.",
    "files": {
      "README.md": "# Demo project\n"
    }
  }'
```

Response:
```json
{"task_id": "b3f1...", "status": "pending", "goal": "Add an is_palindrome..."}
```

You can also point at an existing codebase already on the server via `"codebase_path": "/abs/path"`.

### `GET /tasks/{task_id}` — poll status and results

```bash
curl http://localhost:8000/tasks/b3f1... -H "X-API-Key: change-me-dev-key"
```

Returns `status` (`pending|running|awaiting_feedback|completed|failed`), the current plan, file
changes, latest test/lint results, and the latest evaluation report.

### `GET /tasks/{task_id}/stream` — live SSE stream

```bash
curl -N http://localhost:8000/tasks/b3f1.../stream -H "X-API-Key: change-me-dev-key"
```

Streams every `agent_thought`, `tool_call`, `tool_result`, `memory_compression`,
`approval_requested`, and `task_finalized` event as it happens, plus a `heartbeat` every 15s.
Late subscribers automatically receive the full history first (event replay).

### `POST /tasks/{task_id}/feedback` — human-in-the-loop

Two uses:

**1. Approve/reject a destructive command** (e.g. the Coder asked to run `git push`):
```bash
curl -X POST http://localhost:8000/tasks/b3f1.../feedback \
  -H "X-API-Key: change-me-dev-key" -H "Content-Type: application/json" \
  -d '{"feedback": "", "approve_pending_action": false}'
```

**2. Guide one more revision after automated cycles are exhausted:**
```bash
curl -X POST http://localhost:8000/tasks/b3f1.../feedback \
  -H "X-API-Key: change-me-dev-key" -H "Content-Type: application/json" \
  -d '{"feedback": "The edge case for empty strings is still failing — please handle len(s) == 0."}'
```

### `GET /tasks` — list all tasks

```bash
curl http://localhost:8000/tasks -H "X-API-Key: change-me-dev-key"
```

See `examples/example_requests.py` for a full runnable Python client, and `examples/tasks.md`
for three worked example tasks.

---

## 5. Configuration reference

All settings are environment variables (see `.env.example`), loaded via `app/config.py`:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` \| `openai` \| `ollama` |
| `ANTHROPIC_MODEL` / `OPENAI_MODEL` / `OLLAMA_MODEL` | — | Model name per provider |
| `API_KEY` / `REQUIRE_API_KEY` | — / `true` | API authentication |
| `WORKSPACE_ROOT` | `./workspace_sandbox` | Jail root for all file/terminal operations |
| `MAX_FILE_SIZE_BYTES` | `2_000_000` | Per-file write cap |
| `COMMAND_TIMEOUT_SECONDS` | `60` | Terminal command timeout |
| `MAX_REVISION_CYCLES` | `4` | Review→Code loop bound |
| `MAX_DEBUG_ATTEMPTS` | `3` | Test→Debug loop bound |
| `QUALITY_THRESHOLD` | `7.5` | Minimum overall review score (0–10) to accept a solution |
| `CHROMA_PERSIST_DIR` | `./chroma_store` | Long-term memory vector store location |

---

## 6. Known limitations / notes

- `ruff` and `mypy` must be installed in the execution environment for lint/type-check results to
  be meaningful — if absent, the Tester agent reports the shell's "command not found" as a
  non-fatal lint/type-check failure (tests themselves are unaffected).
- The Filesystem/Terminal MCP servers are custom, purpose-built implementations of the MCP
  *pattern* (tool registry + structured calls + uniform safety/observability), not built on the
  official `mcp` Python SDK — this keeps the safety layer (path jailing, command allowlisting)
  fully auditable in ~150 lines per server. Swapping in the official SDK's transport layer later
  would not require changing agent code, since agents only ever call `server.call_tool(...)`.
- Long-term memory requires network access to download ChromaDB's default embedding model on
  first use; if unavailable, it transparently falls back to a keyword-overlap store (verified in
  `tests/test_mcp_memory.py`).
