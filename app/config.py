"""
Centralized application configuration.

All tunables (safety limits, model selection, quality thresholds) live here
and are loaded from environment variables / .env so behavior can be changed
without touching code.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ---- LLM provider ----
    llm_provider: Literal["anthropic", "openai", "ollama"] = "anthropic"

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:14b"

    # ---- API security ----
    api_key: str = "change-me-dev-key"
    require_api_key: bool = True

    # ---- Safety / sandbox ----
    workspace_root: str = "./workspace_sandbox"
    max_file_size_bytes: int = 2_000_000
    command_timeout_seconds: int = 60

    # Allowlisted terminal commands (first token of the command line).
    allowed_commands: tuple[str, ...] = (
        "pytest", "python", "python3", "pip", "pip3",
        "ruff", "flake8", "black", "mypy", "pyright",
        "git", "ls", "cat", "echo", "node", "npm", "npx",
        "jest", "eslint", "prettier",
    )
    # Commands that mutate history/remote state and require human approval.
    destructive_commands: tuple[str, ...] = (
        "rm", "rmdir", "git push", "git reset --hard", "git clean",
        "sudo", "shutdown", "reboot", "kill", "mv",
    )

    # ---- Orchestration ----
    max_revision_cycles: int = 4
    quality_threshold: float = 7.5
    max_debug_attempts: int = 3

    # ---- Memory ----
    chroma_persist_dir: str = "./chroma_store"
    long_term_memory_collection: str = "agent_long_term_memory"
    short_term_max_tokens: int = 12000  # trigger compression above this

    # ---- Logging ----
    log_level: str = "INFO"

    @property
    def workspace_path(self) -> Path:
        p = Path(self.workspace_root).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
