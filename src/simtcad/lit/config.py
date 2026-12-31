"""User settings for literature watch (~/.simtcad/lit/config.toml).

[replication]
max_replications = 0        # 0 / "none" = unlimited (default). Otherwise max papers attempted per weekly run.
time_budget_s = ...         # optional wall-clock budget for the replication stage (unset = no limit)
cost_budget_usd = ...       # optional estimated LLM cost budget (unset = no limit)
llm_cost_per_call_usd = 0.02 # estimate used to account cost_budget_usd
timeout_s = 180             # per-simulation timeout
pass_rel_tol = 0.2          # relative tolerance for pass/fail comparison

[fetch]
sources = ["arxiv", "openalex", "semanticscholar", "crossref"]
max_results_per_query = 50
mailto = ""                 # optional contact e-mail for the OpenAlex/Crossref polite pool
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from simtcad.lit.paths import config_path

DEFAULT_SOURCES = ["arxiv", "openalex", "semanticscholar", "crossref"]


def parse_cap(value: Any) -> int:
    """Parse a replication cap. 0, None, 'none', 'unlimited', '' -> 0 (unlimited)."""
    if value is None:
        return 0
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("", "none", "unlimited", "all", "inf"):
            return 0
        value = int(v)
    n = int(value)
    if n < 0:
        raise ValueError("max replications must be >= 0 (0 = unlimited)")
    return n


@dataclass
class LitConfig:
    max_replications: int = 0
    time_budget_s: float | None = None
    cost_budget_usd: float | None = None
    llm_cost_per_call_usd: float = 0.02
    timeout_s: float = 180.0
    pass_rel_tol: float = 0.2
    sources: list[str] = field(default_factory=lambda: list(DEFAULT_SOURCES))
    max_results_per_query: int = 50
    mailto: str = ""
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_replications": self.max_replications if self.max_replications else "none (unlimited)",
            "time_budget_s": self.time_budget_s,
            "cost_budget_usd": self.cost_budget_usd,
            "llm_cost_per_call_usd": self.llm_cost_per_call_usd,
            "timeout_s": self.timeout_s,
            "pass_rel_tol": self.pass_rel_tol,
            "sources": self.sources,
            "max_results_per_query": self.max_results_per_query,
            "mailto": self.mailto,
            "path": self.path,
        }


def load_config(path: str | Path | None = None) -> LitConfig:
    p = Path(path) if path else config_path()
    cfg = LitConfig(path=str(p))
    if not p.is_file():
        return cfg
    with p.open("rb") as f:
        data = tomllib.load(f)
    rep = data.get("replication", {})
    cfg.max_replications = parse_cap(rep.get("max_replications", 0))
    if rep.get("time_budget_s") is not None:
        cfg.time_budget_s = float(rep["time_budget_s"])
    if rep.get("cost_budget_usd") is not None:
        cfg.cost_budget_usd = float(rep["cost_budget_usd"])
    cfg.llm_cost_per_call_usd = float(rep.get("llm_cost_per_call_usd", cfg.llm_cost_per_call_usd))
    cfg.timeout_s = float(rep.get("timeout_s", cfg.timeout_s))
    cfg.pass_rel_tol = float(rep.get("pass_rel_tol", cfg.pass_rel_tol))
    fetch = data.get("fetch", {})
    if fetch.get("sources"):
        cfg.sources = [str(s) for s in fetch["sources"]]
    cfg.max_results_per_query = int(fetch.get("max_results_per_query", cfg.max_results_per_query))
    cfg.mailto = str(fetch.get("mailto", ""))
    return cfg


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def save_config(cfg: LitConfig, path: str | Path | None = None) -> Path:
    p = Path(path) if path else config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# SimTCAD literature-watch settings", "", "[replication]",
             f"max_replications = {cfg.max_replications}  # 0 = unlimited"]
    if cfg.time_budget_s is not None:
        lines.append(f"time_budget_s = {cfg.time_budget_s!r}")
    if cfg.cost_budget_usd is not None:
        lines.append(f"cost_budget_usd = {cfg.cost_budget_usd!r}")
    lines += [f"llm_cost_per_call_usd = {cfg.llm_cost_per_call_usd!r}",
              f"timeout_s = {cfg.timeout_s!r}", f"pass_rel_tol = {cfg.pass_rel_tol!r}", "",
              "[fetch]", f"sources = {_fmt(cfg.sources)}",
              f"max_results_per_query = {cfg.max_results_per_query}", f"mailto = {_fmt(cfg.mailto)}", ""]
    p.write_text("\n".join(lines), encoding="utf-8")
    return p
