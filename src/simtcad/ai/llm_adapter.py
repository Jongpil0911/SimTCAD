"""Provider-agnostic LLM adapter interface for AI-assisted TCAD design.

All API keys are read strictly from environment variables (never stored in code or decks):
  - OpenAI:    OPENAI_API_KEY
  - Anthropic: ANTHROPIC_API_KEY
  - xAI:       XAI_API_KEY
  - Local:     SIMTCAD_LLM_BASE_URL (default http://localhost:11434/v1)
When no key is present (or provider="offline"), OfflineHeuristicAdapter provides a deterministic
zero-dependency fallback so optimization loops and tests run reliably offline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import os
import urllib.request
from typing import Any


class LLMAdapter(ABC):
    """Abstract provider-agnostic LLM interface."""

    provider: str = "base"

    @abstractmethod
    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Return a structured JSON object for a TCAD design proposal or deck translation."""


class _OpenAICompatibleAdapter(LLMAdapter):
    """Shared HTTP client for OpenAI-compatible chat/completions APIs (OpenAI, xAI, Ollama/vLLM)."""

    def __init__(self, base_url: str, model: str, api_key: str, provider: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.provider = provider

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        return json.loads(content)


class OpenAIAdapter(_OpenAICompatibleAdapter):
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")
        super().__init__("https://api.openai.com/v1", model, key, "openai")


class XAIAdapter(_OpenAICompatibleAdapter):
    def __init__(self, model: str = "grok-3-mini") -> None:
        key = os.environ.get("XAI_API_KEY", "")
        if not key:
            raise EnvironmentError("XAI_API_KEY environment variable is not set.")
        super().__init__("https://api.x.ai/v1", model, key, "xai")


class OllamaLocalAdapter(_OpenAICompatibleAdapter):
    def __init__(self, model: str = "qwen2.5:14b") -> None:
        base = os.environ.get("SIMTCAD_LLM_BASE_URL", "http://localhost:11434/v1")
        key = os.environ.get("SIMTCAD_LLM_API_KEY", "ollama")
        super().__init__(base, model, key, "local")


class AnthropicAdapter(LLMAdapter):
    provider = "anthropic"

    def __init__(self, model: str = "claude-3-5-haiku-latest") -> None:
        self.model = model
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY environment variable is not set.")

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "max_tokens": 512,
            "system": system_prompt + " Respond strictly with valid JSON.",
            "messages": [{"role": "user", "content": user_prompt}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["content"][0]["text"]
        return json.loads(text)


class OfflineHeuristicAdapter(LLMAdapter):
    """Deterministic offline adapter used when no external LLM API key is configured."""

    provider = "offline"

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return {
            "strategy": "gp_bayesian_optimization",
            "rationale": "Offline deterministic fallback: delegating candidate selection to GP-BO surrogate.",
        }


def create_llm_adapter(provider: str = "auto", model: str | None = None) -> LLMAdapter:
    """Instantiate an LLM adapter by provider name, or auto-detect from env vars with offline fallback."""
    prov = provider.lower()
    if prov == "offline":
        return OfflineHeuristicAdapter()
    if prov == "openai":
        return OpenAIAdapter(model=model or "gpt-4o-mini")
    if prov == "anthropic":
        return AnthropicAdapter(model=model or "claude-3-5-haiku-latest")
    if prov == "xai":
        return XAIAdapter(model=model or "grok-3-mini")
    if prov == "local":
        return OllamaLocalAdapter(model=model or "qwen2.5:14b")
    if prov == "auto":
        if os.environ.get("XAI_API_KEY"):
            return XAIAdapter(model=model or "grok-3-mini")
        if os.environ.get("OPENAI_API_KEY"):
            return OpenAIAdapter(model=model or "gpt-4o-mini")
        if os.environ.get("ANTHROPIC_API_KEY"):
            return AnthropicAdapter(model=model or "claude-3-5-haiku-latest")
        return OfflineHeuristicAdapter()
    raise ValueError(f"Unknown LLM provider: {provider!r}")
