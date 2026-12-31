"""Collect simulation, comparison and literature records for research notes."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .sanitize import plain

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
FOLDER = {
    "simulation": "Simulations",
    "comparison": "Comparisons",
    "literature": "Literature",
    "decision": "Decisions",
}
PROVENANCE = {
    "measured": "measured",
    "measurement": "measured",
    "experimental": "measured",
    "simulated": "simulated-literature",
    "simulated-literature": "simulated-literature",
    "simulated_literature": "simulated-literature",
    "analytic": "analytic",
    "analytical": "analytic",
}


@dataclass
class Record:
    kind: str
    key: str
    title: str
    data: dict[str, Any]
    source_run_id: str = ""
    device: str = ""
    models: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    topics: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    provenance: list[str] = field(default_factory=list)
    references: list[Any] = field(default_factory=list)
    figures: list[Path] = field(default_factory=list)
    decks: dict[str, str] = field(default_factory=dict)
    curves: list[Path] = field(default_factory=list)
    date: str = ""
    related: list[str] = field(default_factory=list)


def as_list(v: Any) -> list[Any]:
    if v is None or v == "":
        return []
    if isinstance(v, (list, tuple, set)):
        return list(v)
    return [v]


def unique(values: list[Any]) -> list[Any]:
    out = []
    for v in values:
        if v not in ("", None) and v not in out:
            out.append(v)
    return out


def digest(v: Any) -> str:
    return hashlib.sha256(json.dumps(plain(v), ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_json(p: Path) -> dict[str, Any]:
    d = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise ValueError(f"Expected a JSON object: {p.name}")
    return d


def collect_provenance(data: Any) -> list[str]:
    found: list[str] = []

    def walk(v: Any, key: str = "") -> None:
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, str(k).lower())
        elif isinstance(v, list):
            for x in v:
                walk(x, key)
        elif isinstance(v, str) and key in {
            "provenance", "provenance_tags", "reference_tag", "tag", "data_type", "tags"
        }:
            q = PROVENANCE.get(v.lower())
            if q and q not in found:
                found.append(q)

    walk(data)
    return found


def file_date(p: Path, tz: Any = None) -> str:
    dt = datetime.fromtimestamp(p.stat().st_mtime, tz=tz) if tz else datetime.fromtimestamp(p.stat().st_mtime).astimezone()
    return dt.date().isoformat()


def _resolve_file(value: Any, base: Path) -> Path | None:
    if not value:
        return None
    p = Path(str(value)).expanduser()
    options = [p] if p.is_absolute() else [base / p, Path.cwd() / p]
    options.append(base / p.name)
    for q in options:
        if q.is_file():
            return q.resolve()
    return None


def _figures(data: dict[str, Any], base: Path | None, scan: bool = False) -> list[Path]:
    out: list[Path] = []
    for v in as_list(data.get("figures")):
        q = _resolve_file(v, base or Path.cwd())
        if q is None:
            raise FileNotFoundError(f"Figure not found: {Path(str(v)).name}")
        if q.suffix.lower() not in IMAGE_EXTS | {".svg"}:
            raise ValueError(f"Unsupported figure format: {q.suffix}")
        out.append(q)
    if scan and base and base.is_dir():
        for q in sorted(base.iterdir()):
            if q.is_file() and not q.is_symlink() and q.suffix.lower() in IMAGE_EXTS:
                out.append(q.resolve())
    return unique(out)


def extract_models(physics: Any) -> list[str]:
    if not isinstance(physics, dict):
        return [str(x) for x in as_list(physics)]
    out: list[str] = []
    for k, v in physics.items():
        kl = k.lower()
        if isinstance(v, bool):
            if v and (kl.startswith("enable_") or kl in ("srh", "auger")):
                out.append(k[7:] if kl.startswith("enable_") else k)
        elif isinstance(v, str) and v and v.lower() not in ("none", "off", "false"):
            if any(t in kl for t in ("model", "statistic", "mobility", "recombination", "quant")):
                out.append(v)
        elif isinstance(v, dict):
            out.extend(extract_models(v))
        elif isinstance(v, list) and "model" in kl:
            out.extend(str(x) for x in v)
    return unique(out)


def simulation_record(source: Any, tz: Any = None) -> Record:
    if hasattr(source, "manifest_path"):
        source = source.manifest_path
    p = Path(source)
    if p.is_dir():
        p = p / "manifest.json"
    m = read_json(p)
    if "nodes" not in m:
        raise ValueError(f"Not a simulation manifest: {p}")
    base = p.parent
    decks: dict[str, str] = {}
    snaps = list(m.get("deck_snapshots") or [])
    if m.get("input_deck"):
        snaps.insert(0, m["input_deck"])
    for s in snaps:
        q = _resolve_file(s, base)
        if q:
            decks.setdefault(q.name, q.read_text(encoding="utf-8", errors="replace"))
    if not decks and m.get("deck_path"):
        q = Path(str(m["deck_path"]))
        if q.is_file():
            decks[q.name] = q.read_text(encoding="utf-8", errors="replace")

    device = str(m.get("device_type") or "unknown")
    models: list[str] = []
    nodes = []
    curves: list[Path] = []
    params: dict[str, Any] = {}
    for n in m.get("nodes") or []:
        settings = n.get("settings") or {}
        physics = settings.get("physics") or {}
        models += extract_models(physics)
        dev = settings.get("device") or {}
        models += [str(x) for x in as_list(n.get("models"))]
        item = {
            "node_id": n.get("node_id"),
            "params": n.get("params") or {},
            "device_params": dev,
            "physics": physics,
            "solve": settings.get("solve") or {},
            "converged": n.get("converged"),
            "elapsed_s": n.get("elapsed_s"),
            "metrics": n.get("metrics") or {},
            "mesh_stats": n.get("mesh_stats") or {},
        }
        for k in ("convergence", "warnings", "error"):
            if k in n:
                item[k] = n[k]
        nodes.append(item)
        if len(nodes) == 1 and isinstance(dev, dict):
            params.update(dev)
        for k, v in (n.get("params") or {}).items():
            if len(m.get("nodes") or []) == 1:
                params[k] = v
            else:
                prev = params.get(k)
                if k not in params or not isinstance(prev, list):
                    params[k] = [v] if k not in params or prev == v else unique([prev, v])
                elif v not in prev:
                    prev.append(v)
        c = _resolve_file(n.get("csv_path"), base)
        if c:
            curves.append(c)

    models += [str(x) for x in as_list(m.get("models"))]
    project = str(m.get("project_name") or base.name)
    topics = [str(x) for x in as_list(m.get("topics"))] or ["simulation"]
    for n in nodes:
        mode = n["solve"].get("mode") if isinstance(n["solve"], dict) else None
        if mode in ("transient", "breakdown", "ac"):
            topics.append(mode)
        if any(k in model.lower() for model in models for k in ("trap",)):
            topics.append("traps")
    if any(n["converged"] is False for n in nodes):
        topics.append("convergence")

    data = {
        "project": project,
        "device": device,
        "deck_file": Path(str(m.get("source_deck") or m.get("deck_path") or "")).name,
        "nodes": nodes,
    }
    for k in ("provenance", "references", "calibration", "compat_notes", "resolved_params"):
        if m.get(k):
            data[k] = m[k]
    figs = _figures(m, base, scan=True)
    identity_data = dict(data)
    identity_data["nodes"] = [{k: v for k, v in n.items() if k != "elapsed_s"} for n in nodes]
    h = digest({"data": identity_data, "decks": decks, "curves": [file_hash(c) for c in curves]})[:12]
    run_id = str(m.get("run_id") or f"{project}-{h}")
    return Record(
        kind="simulation", key=run_id, title=f"{project} — simulation",
        data=data, source_run_id=run_id, device=device, models=unique(models),
        params=params, topics=unique(topics), tags=[str(x) for x in as_list(m.get("tags"))],
        provenance=collect_provenance(m), references=as_list(m.get("references")),
        figures=figs, decks=decks, curves=curves,
        date=str(m.get("date") or file_date(p, tz))[:10],
    )


def generic_record(kind: str, source: Any, base: Path | None = None, tz: Any = None) -> Record:
    if hasattr(source, "summary") and callable(source.summary) and not isinstance(source, dict):
        source = source.summary()
    date = ""
    scan = False
    p = None
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.is_dir():
            p = p / f"{kind}.json"
        d = read_json(p)
        base = p.parent
        date = file_date(p, tz)
        scan = kind == "comparison" and (base / "comparison.png").is_file()
    elif isinstance(source, dict):
        d = dict(source)
    else:
        raise TypeError("Expected a JSON path or a mapping")
    data = {k: v for k, v in d.items() if k not in ("figures",)}
    prov = collect_provenance(d)
    refs = as_list(d.get("references"))
    if d.get("reference") is not None:
        refs.append(d["reference"])
    default_title = {
        "comparison": "Simulation vs reference comparison",
        "decision": "Research decision",
        "literature": "Weekly literature report",
        "simulation": "Simulation",
    }[kind]
    title = str(d.get("title") or (d.get("id") and f"{default_title} {d['id']}") or default_title)
    if kind == "comparison" and not d.get("title") and p is not None:
        title = f"{p.parent.name} — comparison"
    explicit = d.get("id") or (d.get("run_id") if kind != "comparison" else None)
    key = str(explicit or f"{kind}-{digest(data)[:12]}")
    if kind == "decision":
        decision = d.get("decision") or d.get("text")
        if not decision:
            raise ValueError("A decision note requires 'decision' or 'text'")
    device = d.get("device") or d.get("device_type") or ""
    params = d.get("params") or {}
    if not isinstance(params, dict):
        params = {"values": params}
    figs = _figures(d, base, scan=False)
    if scan and base:
        figs.append((base / "comparison.png").resolve())
    return Record(
        kind=kind, key=key, title=title, data=plain(data),
        source_run_id=str(d.get("source_run_id") or d.get("run_id") or ""),
        device=str(device), models=[str(x) for x in as_list(d.get("models"))],
        params=plain(params), topics=unique([str(x) for x in as_list(d.get("topics"))] or [kind]),
        tags=[str(x) for x in as_list(d.get("tags"))], provenance=prov,
        references=plain(refs), figures=unique(figs),
        date=str(d.get("date") or date)[:10],
        related=[str(x) for x in as_list(d.get("related"))],
    )


def literature_record(source: str | Path, tz: Any = None) -> Record:
    p = Path(source)
    if p.is_dir():
        choices = [p / "report_ko.md", p / "report_en.md", p / "report.md", p / "trends.json"]
        found = next((q for q in choices if q.is_file()), None)
        if found is None:
            raise FileNotFoundError(f"No literature report in {p}")
        p = found
    base = p.parent
    data: dict[str, Any] = {}
    if p.suffix.lower() == ".json":
        obj = read_json(p)
        if p.name in ("trends.json", "replication.json"):
            data[p.stem] = obj
        else:
            data = obj
    else:
        md = p.read_text(encoding="utf-8")
        # Demote headings so the embedded report stays under the note section.
        lines = []
        for line in md.splitlines():
            if line.startswith("#"):
                line = "##" + line
            lines.append(line)
        data["report"] = "\n".join(lines)

    if p.name in ("report_ko.md", "report_en.md", "report.md", "trends.json", "replication.json"):
        for name in ("trends", "replication"):
            q = base / f"{name}.json"
            if q.is_file() and name not in data and name != "trends":
                data[name] = read_json(q)
            elif q.is_file() and name == "trends":
                tr = read_json(q)
                data["themes"] = {
                    k: {kk: vv for kk, vv in v.items() if kk in ("title", "count", "oa_count")}
                    if isinstance(v, dict) else v
                    for k, v in (tr.get("themes") or {}).items()
                }
    week = str(data.get("week") or base.name)
    topics = [str(x) for x in as_list(data.get("topics"))]
    if isinstance(data.get("themes"), dict):
        topics += [str(k) for k in data["themes"]]
    elif isinstance(data.get("themes"), list):
        topics += [str(x) for x in data["themes"]]
    repl = data.get("replication")
    devices = []
    if isinstance(repl, dict):
        devices = unique([str(r.get("device_type")) for r in repl.get("results", [])
                          if isinstance(r, dict) and r.get("device_type")])
    return Record(
        kind="literature", key=f"literature-{week}", title=f"Weekly literature report {week}",
        data=data, source_run_id=f"literature-{week}",
        device=str(data.get("device") or (devices[0] if len(devices) == 1 else "")),
        topics=unique(topics or ["literature"]), tags=["literature"],
        provenance=collect_provenance(data), references=as_list(data.get("references")),
        figures=_figures(data, base, scan=True),
        date=str(data.get("date") or file_date(p, tz))[:10],
    )


def discover(root: str | Path, exclude: Path | None = None) -> list[tuple[str, Path]]:
    """Find saved simulation runs, comparisons and weekly literature reports."""
    p = Path(root)
    if not p.exists():
        raise FileNotFoundError(f"Sync source not found: {p}")
    if p.is_file():
        return [(classify(p), p)]
    out: list[tuple[str, Path]] = []
    ex = exclude.resolve() if exclude else None
    for current, dirs, files in os.walk(p):
        c = Path(current)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not d.startswith(".venv")
                         and d not in ("node_modules", "__pycache__")
                         and (ex is None or (c / d).resolve() != ex))
        if "manifest.json" in files:
            try:
                m = read_json(c / "manifest.json")
            except (OSError, ValueError):
                m = {}
            if "nodes" in m:
                out.append(("simulation", c / "manifest.json"))
        if "comparison.json" in files:
            out.append(("comparison", c / "comparison.json"))
        if "report_ko.md" in files and ((c / "trends.json").exists() or len(c.name) == 8 and "-W" in c.name):
            out.append(("literature", c))
        elif "report_en.md" in files and (c / "trends.json").exists():
            out.append(("literature", c))
        for f in sorted(files):
            if f.endswith(".decision.json"):
                out.append(("decision", c / f))
    return out


def classify(p: Path) -> str:
    if p.is_dir():
        if (p / "manifest.json").is_file():
            return "simulation"
        if (p / "comparison.json").is_file():
            return "comparison"
        if any((p / n).is_file() for n in ("report_ko.md", "report_en.md", "report.md", "trends.json")):
            return "literature"
        raise ValueError(f"Cannot determine note type for directory: {p}")
    if p.suffix.lower() == ".md" or p.name in ("trends.json", "replication.json"):
        return "literature"
    d = read_json(p)
    k = d.get("note_type") or d.get("type")
    if k in FOLDER:
        return str(k)
    if "nodes" in d:
        return "simulation"
    if p.name.endswith(".decision.json") or "decision" in d:
        return "decision"
    if p.name == "comparison.json" or "curves" in d or "metrics" in d:
        return "comparison"
    if "week" in d:
        return "literature"
    raise ValueError(f"Cannot determine note type for file: {p}")


def load_record(kind: str, source: Any, tz: Any = None) -> Record:
    if kind == "simulation":
        return simulation_record(source, tz)
    if kind == "literature":
        return literature_record(source, tz)
    if kind in ("comparison", "decision"):
        return generic_record(kind, source, tz=tz)
    raise ValueError(f"Unknown note type: {kind}")
