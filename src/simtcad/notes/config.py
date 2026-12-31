"""Configuration and AI CLI detection for research notes."""

from __future__ import annotations

import importlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]


class NotesDisabled(RuntimeError):
    """Research notes are disabled or no AI CLI is connected."""


@dataclass
class NotesConfig:
    enabled: bool = False
    mode: str = "obsidian"
    vault_path: str = ""
    ai_cli: Any = "auto"
    attachments_dir: str = "attachments"
    language: str = "ko"
    draft: bool = True
    timezone: str = ""
    timeout_s: float = 180.0
    generate_figures: bool = True
    results_dir: str = "results"
    literature_dir: str = ""
    quartz_build: bool = False
    quartz_build_command: Any = None
    quartz_build_cwd: str = ""
    redact_terms: Any = None
    config_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_config(path: str | Path | None = None) -> Path | None:
    explicit = path or os.environ.get("SIMTCAD_NOTES_CONFIG")
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Notes config not found: {p}")
        return p
    user = Path.home() / ".simtcad" / "notes"
    candidates = [
        Path.cwd() / "simtcad-notes.toml",
        Path.cwd() / "simtcad-notes.yaml",
        Path.cwd() / "simtcad-notes.yml",
        Path.cwd() / "simtcad.toml",
        user / "config.toml",
        user / "config.yaml",
        user / "config.yml",
    ]
    for p in candidates:
        if p.is_file():
            if p.name == "simtcad.toml":
                with p.open("rb") as f:
                    if "notes" not in tomllib.load(f):
                        continue
            return p.resolve()
    return None


def load_config(path: str | Path | None = None) -> NotesConfig:
    p = find_config(path)
    if p is None:
        return NotesConfig()
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    elif p.suffix.lower() == ".toml":
        with p.open("rb") as f:
            data = tomllib.load(f)
    else:
        raise ValueError("Notes config must be a .toml, .yaml or .yml file")
    if not isinstance(data, dict):
        raise ValueError("Notes config must contain a mapping")
    section = data.get("notes", {})
    if not isinstance(section, dict):
        raise ValueError("'notes' must be a table/mapping")
    values = dict(section)
    for k, v in data.items():
        if isinstance(k, str) and k.startswith("notes."):
            values[k[6:]] = v

    allowed = {f.name for f in fields(NotesConfig)} - {"config_path"}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError("Unknown notes settings: " + ", ".join(sorted(unknown)))
    cfg = NotesConfig(**values)
    cfg.config_path = str(p)
    for name in ("enabled", "draft", "generate_figures", "quartz_build"):
        if not isinstance(getattr(cfg, name), bool):
            raise ValueError(f"notes.{name} must be true or false")
    if cfg.mode not in ("obsidian", "quartz"):
        raise ValueError("notes.mode must be 'obsidian' or 'quartz'")
    if cfg.language not in ("ko", "en"):
        raise ValueError("notes.language must be 'ko' or 'en'")
    for name in ("attachments_dir", "vault_path", "timezone", "results_dir",
                 "literature_dir", "quartz_build_cwd"):
        if not isinstance(getattr(cfg, name), str):
            raise ValueError(f"notes.{name} must be a string")
    a = cfg.ai_cli
    if not (isinstance(a, str) or (isinstance(a, list) and a and all(isinstance(x, str) and x for x in a))):
        raise ValueError("notes.ai_cli must be a command or a list of arguments")
    cfg.timeout_s = float(cfg.timeout_s)
    if not 0 < cfg.timeout_s <= 240:
        raise ValueError("notes.timeout_s must be greater than 0 and at most 240 seconds")
    if cfg.redact_terms is None:
        cfg.redact_terms = []
    if not isinstance(cfg.redact_terms, list) or not all(isinstance(x, str) for x in cfg.redact_terms):
        raise ValueError("notes.redact_terms must be a list of strings")
    att = Path(cfg.attachments_dir.replace("\\", "/"))
    if not cfg.attachments_dir or att.is_absolute() or ".." in att.parts or ":" in cfg.attachments_dir:
        raise ValueError("notes.attachments_dir must be a relative path inside the vault")
    for name in ("vault_path", "results_dir", "literature_dir", "quartz_build_cwd"):
        v = getattr(cfg, name)
        if v:
            q = Path(v).expanduser()
            if not q.is_absolute():
                q = p.parent / q
            setattr(cfg, name, str(q.resolve()))
    if cfg.timezone:
        from zoneinfo import ZoneInfo
        ZoneInfo(cfg.timezone)
    if cfg.mode == "quartz" and cfg.vault_path:
        q = Path(cfg.vault_path)
        if q.name != "content" and any(
            (q / n).exists() for n in ("quartz.config.ts", "quartz.config.yaml", "quartz.config.js")
        ):
            cfg.vault_path = str(q / "content")
    return cfg


def parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    i, j = text.find("{"), text.rfind("}")
    if i >= 0 and j > i:
        text = text[i:j + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("AI CLI did not return a JSON object")
    return data


class CLIBackend:
    def __init__(self, name: str, argv: list[str], timeout_s: float, adapter: Any = None):
        self.name = name
        self.argv = argv
        self.timeout_s = timeout_s
        self.adapter = adapter

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        system += " Respond strictly with valid JSON."
        if self.adapter is not None:
            inner = getattr(self.adapter, "inner", self.adapter)
            if hasattr(inner, "timeout_s"):
                inner.timeout_s = self.timeout_s
            result = self.adapter.complete_json(system, user)
            if not isinstance(result, dict):
                raise ValueError("AI CLI did not return a JSON object")
            return result
        prompt = system + "\n\n" + user
        has_prompt = any("{prompt}" in x for x in self.argv[1:])
        argv = [self.argv[0]] + [x.replace("{prompt}", prompt) for x in self.argv[1:]]
        with tempfile.TemporaryDirectory(prefix="simtcad-notes-") as tmp:
            proc = subprocess.run(
                argv,
                input=None if has_prompt else prompt,
                stdin=subprocess.DEVNULL if has_prompt else None,
                capture_output=True, text=True, encoding="utf-8",
                timeout=self.timeout_s, check=False, cwd=tmp,
            )
        if proc.returncode:
            raise RuntimeError(f"AI CLI failed ({proc.returncode}): {proc.stderr[-500:]}")
        return parse_json(proc.stdout)


def detect_cli(cfg: NotesConfig) -> CLIBackend | None:
    """Detect an AI CLI. API keys alone never enable research notes."""
    a = cfg.ai_cli
    if isinstance(a, str):
        s = a.strip()
        low = s.lower()
        if low in ("", "none", "off", "offline", "false", "openai", "anthropic", "xai", "local"):
            return None
        if low in ("auto", "claude", "claude-cli"):
            try:
                lit = importlib.import_module("simtcad.lit.llm")
            except ModuleNotFoundError as e:
                if e.name not in ("simtcad.lit", "simtcad.lit.llm"):
                    raise
                lit = None
            if lit is not None:
                # Explicit CLI selection preserves CLI-only behavior when API keys are also set.
                backend = lit.detect_backend("claude-cli")
                return CLIBackend("claude-cli", [], cfg.timeout_s, backend) if backend is not None else None
            exe = shutil.which("claude")
            if not exe:
                return None
            return CLIBackend("claude-cli", [os.path.abspath(exe), "-p", "{prompt}"], cfg.timeout_s)
        if shutil.which(os.path.expanduser(s)):
            argv = [os.path.expanduser(s)]
        else:
            argv = shlex.split(s, posix=(os.name != "nt"))
    else:
        argv = list(a)
    if not argv:
        return None
    exe = shutil.which(os.path.expanduser(argv[0]))
    if not exe:
        return None
    exe = os.path.abspath(exe)
    return CLIBackend(Path(exe).name, [exe] + argv[1:], cfg.timeout_s)


def get_status(cfg: NotesConfig, plain_mode: bool = False) -> tuple[dict[str, Any], CLIBackend | None]:
    backend = None
    reason = ""
    if not cfg.enabled:
        reason = ("Research notes are disabled (notes.enabled = false). "
                  "연구 노트가 꺼져 있습니다. notes.enabled = true로 설정하고 AI CLI를 연결하세요.")
    else:
        backend = detect_cli(cfg)
        if not cfg.vault_path:
            reason = "Research notes are disabled: notes.vault_path is not set. 볼트 경로를 설정하세요."
        elif backend is None and not plain_mode:
            reason = ("Research notes are disabled: no AI CLI is connected. "
                      "AI CLI가 연결되지 않아 연구 노트를 작성하지 않습니다. "
                      "notes.ai_cli를 설정하거나 Claude Code를 PATH에 설치하세요.")
    active = not reason
    status = {
        "enabled": cfg.enabled,
        "active": active,
        "mode": cfg.mode,
        "vault_path": cfg.vault_path,
        "attachments_dir": cfg.attachments_dir,
        "ai_cli": "plain" if active and plain_mode else (backend.name if backend else "none"),
        "config": cfg.config_path or None,
        "message": "Research notes are enabled." if active else reason,
    }
    return status, backend if active and not plain_mode else None


def require_backend(cfg: NotesConfig, plain_mode: bool = False) -> CLIBackend | None:
    status, backend = get_status(cfg, plain_mode)
    if not status["active"]:
        raise NotesDisabled(status["message"])
    return backend
