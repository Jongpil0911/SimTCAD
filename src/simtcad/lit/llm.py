"""AI backend detection for literature watch.

Order: explicit provider -> ANTHROPIC_API_KEY -> OPENAI_API_KEY -> XAI_API_KEY -> `claude` CLI on PATH.
Returns None when no backend is available; callers then use deterministic fallbacks.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from typing import Any

from simtcad.ai.llm_adapter import LLMAdapter, create_llm_adapter


class ClaudeCLIAdapter(LLMAdapter):
    """Uses the Claude Code CLI non-interactively: `claude -p <prompt>`."""

    provider = "claude-cli"

    def __init__(self, binary: str = "claude", timeout_s: float = 180.0) -> None:
        self.binary = binary
        self.timeout_s = timeout_s
        self.calls = 0

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        prompt = system_prompt + "\n\n" + user_prompt
        proc = subprocess.run([self.binary, "-p", prompt], capture_output=True, text=True,
                              timeout=self.timeout_s, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"claude CLI failed ({proc.returncode}): {proc.stderr[-500:]}")
        return proc.stdout

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        text = self.complete_text(system_prompt + " Respond strictly with valid JSON.", user_prompt)
        return parse_json_loose(text)


def parse_json_loose(text: str) -> dict[str, Any]:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    else:
        i, j = text.find("{"), text.rfind("}")
        if i >= 0 and j > i:
            text = text[i:j + 1]
    return json.loads(text)


class CountingAdapter(LLMAdapter):
    """Wraps an adapter and counts calls (for the optional cost budget)."""

    def __init__(self, inner: LLMAdapter) -> None:
        self.inner = inner
        self.provider = getattr(inner, "provider", "unknown")
        self.calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        self.calls += 1
        return self.inner.complete_json(system_prompt, user_prompt)


def detect_backend(provider: str = "auto") -> LLMAdapter | None:
    provider = (provider or "auto").lower()
    if provider in ("none", "offline", "off"):
        return None
    if provider == "claude-cli":
        exe = shutil.which("claude")
        return CountingAdapter(ClaudeCLIAdapter(exe)) if exe else None
    if provider in ("openai", "anthropic", "xai", "local"):
        return CountingAdapter(create_llm_adapter(provider))
    if os.environ.get("ANTHROPIC_API_KEY"):
        return CountingAdapter(create_llm_adapter("anthropic"))
    if os.environ.get("OPENAI_API_KEY"):
        return CountingAdapter(create_llm_adapter("openai"))
    if os.environ.get("XAI_API_KEY"):
        return CountingAdapter(create_llm_adapter("xai"))
    exe = shutil.which("claude")
    if exe:
        return CountingAdapter(ClaudeCLIAdapter(exe))
    return None


def backend_name(backend: LLMAdapter | None) -> str:
    return "none" if backend is None else getattr(backend, "provider", "unknown")
