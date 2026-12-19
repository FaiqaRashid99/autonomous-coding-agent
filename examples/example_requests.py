"""
Example client for the Multi-Agent Autonomous Coding Agent API.

Usage:
    # Terminal 1:
    uvicorn app.main:app --port 8000

    # Terminal 2:
    python examples/example_requests.py
"""
from __future__ import annotations

import json
import time

import httpx

BASE_URL = "http://localhost:8000"
API_KEY = "change-me-dev-key"  # must match settings.api_key / .env
HEADERS = {"X-API-Key": API_KEY, "Content-Type": "application/json"}


def create_task(client: httpx.Client, goal: str, files: dict[str, str] | None = None) -> str:
    resp = client.post(f"{BASE_URL}/tasks", headers=HEADERS, json={"goal": goal, "files": files})
    resp.raise_for_status()
    data = resp.json()
    print(f"Created task {data['task_id']} — status: {data['status']}")
    return data["task_id"]


def poll_until_done(client: httpx.Client, task_id: str, timeout_s: int = 600) -> dict:
    start = time.time()
    last_status = None
    while time.time() - start < timeout_s:
        resp = client.get(f"{BASE_URL}/tasks/{task_id}", headers=HEADERS)
        resp.raise_for_status()
        data = resp.json()
        if data["status"] != last_status:
            print(f"  status -> {data['status']}")
            last_status = data["status"]

        if data["status"] == "awaiting_feedback":
            reason = data.get("pending_approval_reason")
            if reason:
                print(f"  Task is waiting for approval: {reason}")
                print("  Auto-rejecting the destructive action for this demo...")
                client.post(f"{BASE_URL}/tasks/{task_id}/feedback", headers=HEADERS,
                            json={"feedback": "", "approve_pending_action": False})
            else:
                print("  Task is waiting for human guidance after exhausting revision cycles.")
                client.post(f"{BASE_URL}/tasks/{task_id}/feedback", headers=HEADERS,
                            json={"feedback": "Please finalize with the current best effort."})

        if data["status"] in ("completed", "failed"):
            return data

        time.sleep(2)
    raise TimeoutError(f"Task {task_id} did not finish within {timeout_s}s")


def stream_task(task_id: str, max_events: int = 30) -> None:
    """Print the first `max_events` SSE events for a task (demonstration only)."""
    print(f"\nStreaming events for task {task_id} (first {max_events}) ...")
    with httpx.Client(timeout=None) as client:
        with client.stream("GET", f"{BASE_URL}/tasks/{task_id}/stream", headers=HEADERS) as resp:
            count = 0
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                payload = json.loads(line[len("data:"):].strip())
                print(f"  [{payload.get('type')}] {payload.get('message') or payload.get('tool') or ''}")
                count += 1
                if count >= max_events:
                    break


def example_1_greenfield_utility() -> None:
    print("\n=== Example 1: Greenfield utility ===")
    with httpx.Client(timeout=60) as client:
        task_id = create_task(
            client,
            goal=(
                "Add an is_palindrome(s: str) -> bool function with tests. It should ignore case, "
                "spaces, and punctuation."
            ),
        )
        result = poll_until_done(client, task_id)
        print(json.dumps(result["state"].get("evaluation"), indent=2))


def example_2_bugfix_with_debug_loop() -> None:
    print("\n=== Example 2: Bugfix requiring the debug loop ===")
    with httpx.Client(timeout=60) as client:
        task_id = create_task(
            client,
            goal=(
                "Fix the bug in calculate_discount() — it should apply the discount percentage "
                "correctly, and 100% discount should result in a price of exactly 0."
            ),
            files={
                "pricing.py": "def calculate_discount(price: float, percent: float) -> float:\n"
                               "    return price - percent\n",
                "test_pricing.py": (
                    "from pricing import calculate_discount\n\n\n"
                    "def test_basic_discount():\n    assert calculate_discount(100, 10) == 90\n\n\n"
                    "def test_full_discount():\n    assert calculate_discount(100, 100) == 0\n"
                ),
            },
        )
        result = poll_until_done(client, task_id)
        print(f"Debug attempts used: {result['state'].get('debug_attempts')}")


def example_3_feature_with_revisions() -> None:
    print("\n=== Example 3: Multi-file feature requiring revision cycles ===")
    with httpx.Client(timeout=60) as client:
        task_id = create_task(
            client,
            goal=(
                "Add a simple in-memory rate limiter class RateLimiter(max_calls, window_seconds) "
                "with an allow(key: str) -> bool method, full test coverage, and docstrings on all "
                "public methods."
            ),
        )
        result = poll_until_done(client, task_id)
        print(f"Revision cycles used: {result['state'].get('revision_count')}")


def example_list_all_tasks() -> None:
    print("\n=== Listing all tasks ===")
    with httpx.Client(timeout=30) as client:
        resp = client.get(f"{BASE_URL}/tasks", headers=HEADERS)
        resp.raise_for_status()
        for t in resp.json()["tasks"]:
            print(f"  {t['task_id']}  [{t['status']}]  {t['goal'][:60]}")


if __name__ == "__main__":
    example_1_greenfield_utility()
    example_2_bugfix_with_debug_loop()
    example_3_feature_with_revisions()
    example_list_all_tasks()
