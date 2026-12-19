"""
Safety policy engine.

This module is the single source of truth for what agents are and are not
allowed to do. It is deliberately independent of any LLM / agent code so it
can be unit-tested in isolation and audited easily.
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path

from app.config import settings


class SafetyViolation(Exception):
    """Raised whenever a requested operation violates a safety policy."""


@dataclass
class CommandCheckResult:
    allowed: bool
    requires_human_approval: bool
    reason: str


def resolve_and_validate_path(requested_path: str, root: Path | None = None) -> Path:
    """
    Resolve `requested_path` against the sandboxed workspace root and make sure
    the resolved path does not escape the sandbox (blocks `..` traversal,
    absolute-path escapes, and symlink escapes).
    """
    root = (root or settings.workspace_path).resolve()
    candidate = (root / requested_path).resolve() if not Path(requested_path).is_absolute() \
        else Path(requested_path).resolve()

    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise SafetyViolation(
            f"Path '{requested_path}' resolves outside the sandboxed workspace root ({root})."
        ) from exc

    return candidate


def check_file_size(size_bytes: int) -> None:
    if size_bytes > settings.max_file_size_bytes:
        raise SafetyViolation(
            f"File size {size_bytes} bytes exceeds the maximum allowed "
            f"({settings.max_file_size_bytes} bytes)."
        )


def check_command(command_line: str) -> CommandCheckResult:
    """
    Validate a shell command against the allowlist and destructive-command
    denylist. Does NOT execute anything.
    """
    stripped = command_line.strip()
    if not stripped:
        return CommandCheckResult(False, False, "Empty command.")

    # Destructive command patterns require explicit human-in-the-loop approval.
    for pattern in settings.destructive_commands:
        if pattern in stripped:
            return CommandCheckResult(
                allowed=False,
                requires_human_approval=True,
                reason=f"Command matches destructive pattern '{pattern}' and requires human approval.",
            )

    try:
        tokens = shlex.split(stripped)
    except ValueError as exc:
        return CommandCheckResult(False, False, f"Could not parse command: {exc}")

    if not tokens:
        return CommandCheckResult(False, False, "Empty command after parsing.")

    binary = tokens[0]
    # Support "git commit" style — allow subcommands of allowlisted binaries.
    if binary not in settings.allowed_commands:
        return CommandCheckResult(
            allowed=False,
            requires_human_approval=False,
            reason=f"Command '{binary}' is not in the allowlist: {settings.allowed_commands}",
        )

    # Shell metacharacters that could be used to escape the sandbox or chain
    # unapproved commands are rejected outright (agents should issue one
    # command at a time through the MCP server).
    forbidden_metachars = ["&&", "||", ";", "|", "`", "$(", ">", "<"]
    for meta in forbidden_metachars:
        if meta in stripped:
            return CommandCheckResult(
                allowed=False,
                requires_human_approval=False,
                reason=f"Command contains forbidden shell metacharacter '{meta}'.",
            )

    return CommandCheckResult(True, False, "OK")
