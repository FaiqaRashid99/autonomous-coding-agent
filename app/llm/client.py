"""
Unified LLM client.

Provides a single async `complete()` interface used by all agents, backed
by whichever provider is configured (`settings.llm_provider`):
- anthropic (Claude)
- openai (GPT)
- ollama (local models)

Keeping this abstraction thin means agent code never touches
provider-specific SDKs directly, which makes swapping models a one-line
config change.
"""
from __future__ import annotations

import json
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings


class LLMError(Exception):
    pass


class LLMClient:
    def __init__(self, provider: str | None = None):
        self.provider = provider or settings.llm_provider

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    async def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 4000,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        """Return raw text completion. If json_mode=True, the caller expects
        the returned string to be parseable JSON (the prompt should already
        instruct the model to respond with JSON only)."""
        if self.provider == "anthropic":
            return await self._complete_anthropic(system, user, max_tokens, temperature)
        if self.provider == "openai":
            return await self._complete_openai(system, user, max_tokens, temperature, json_mode)
        if self.provider == "ollama":
            return await self._complete_ollama(system, user, max_tokens, temperature, json_mode)
        raise LLMError(f"Unknown provider: {self.provider}")

    async def complete_json(self, system: str, user: str, max_tokens: int = 4000) -> dict:
        """Convenience wrapper: complete + parse JSON.

        On a parse failure we re-ask the ORIGINAL question with a stricter reminder
        (up to 3 attempts). Asking a weak model to repair its own broken output
        works poorly, so we regenerate instead."""
        reminder = ("\n\nIMPORTANT: Your previous reply was not valid JSON. Reply with ONE JSON "
                    "object only, matching the requested shape exactly. Escape newlines inside "
                    "strings as \\n. No markdown fences, no commentary.")
        last_err: Exception | None = None
        for attempt in range(3):
            text = await self.complete(system=system, user=user + (reminder if attempt else ""),
                                       max_tokens=max_tokens, temperature=0.0 if attempt == 0 else 0.3,
                                       json_mode=True)
            try:
                return _extract_json(text)
            except (json.JSONDecodeError, ValueError) as exc:
                last_err = exc
        raise ValueError(f"Model did not return valid JSON after 3 attempts: {last_err}")

    # ---- provider backends ------------------------------------------------

    async def _complete_anthropic(self, system: str, user: str, max_tokens: int, temperature: float) -> str:
        if not settings.anthropic_api_key:
            raise LLMError("ANTHROPIC_API_KEY is not configured.")
        import anthropic

        client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        resp = await client.messages.create(
            model=settings.anthropic_model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")

    async def _complete_openai(self, system: str, user: str, max_tokens: int, temperature: float,
                                json_mode: bool) -> str:
        if not settings.openai_api_key:
            raise LLMError("OPENAI_API_KEY is not configured.")
        import openai

        client = openai.AsyncOpenAI(api_key=settings.openai_api_key)
        kwargs: dict[str, Any] = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = await client.chat.completions.create(
            model=settings.openai_model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs,
        )
        return resp.choices[0].message.content or ""

    async def _complete_ollama(self, system: str, user: str, max_tokens: int, temperature: float,
                                json_mode: bool = False) -> str:
        payload: dict[str, Any] = {
            "model": settings.ollama_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            # num_ctx: Ollama's default context is small and silently truncates long prompts.
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
        }
        if json_mode:
            # Constrains decoding to syntactically valid JSON (essential for small local models).
            payload["format"] = "json"
        async with httpx.AsyncClient(base_url=settings.ollama_base_url, timeout=900) as client:
            resp = await client.post("/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "")


def _extract_json(text: str) -> dict:
    """Extract the first top-level JSON object from a string, tolerating
    markdown code fences the model may add despite instructions."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in response.")
    return json.loads(cleaned[start:end + 1])
