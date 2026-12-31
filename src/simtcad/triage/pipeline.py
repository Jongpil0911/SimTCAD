"""End-to-end triage pipeline: scan -> extract -> decide -> (convert/run) -> report."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

from simtcad.triage import capabilities as cap
from simtcad.triage.convert import ConversionError, convert
from simtcad.triage.decide import CAVEAT, HAVE, LICENSE, RUN, STRUCTURE, Decision, decide
from simtcad.triage.runner import Job, run_jobs
from simtcad.triage.deck_device import Features
from simtcad.triage.deck_project import Run, scan_tree


@dataclass
class TriageOptions:
    path: str
    output: str = "triage_out"
    run: bool = False
    jobs: int = 1
    timeout_s: float = 600.0
    default_runtime_s: float = 1800.0
    seats: dict[str, int] = field(default_factory=lambda: {
        "device": 1, "hetero": 1, "traps": 1,
        "parallel": 1, "structure": 3, "process": 1,
    })


def _physics_signature(run: Run) -> str:
    """Hash of the deck with numeric literals blanked: same physics, different parameters."""
    text = re.sub(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", "#", run.deck_text)
    text = re.sub(r"\s+", " ", text)
    return hashlib.sha1((run.tool + "|" + text).encode()).hexdigest()[:10]


def _sweep_electrode(f: Features | None) -> str:
    if f is None:
        return ""
    ramps = [r for r in f.ramps if r.kind == "quasistationary" and r.electrode]
    return ramps[-1].electrode if ramps else ""


def _escalate(rec: dict[str, Any], reason: str) -> None:
    rec["category"] = LICENSE
    rec["base_category"] = LICENSE
    rec["reasons"] = list(rec["reasons"]) + [reason]
    if not rec["licenses"]:
        rec["licenses"] = ["device"]
    if rec["has_existing_result"]:
        rec["category"] = HAVE
        rec["reasons"].append("같은 조건의 commercial TCAD 결과가 이미 있어 라이선스가 필요 없음")


def run_triage(opts: TriageOptions, runs: Iterable[Run] | None = None) -> dict[str, Any]:
    out = Path(opts.output)
    out.mkdir(parents=True, exist_ok=True)
    all_runs = list(runs) if runs is not None else scan_tree(opts.path)
    gan_ok = cap.gan_available()

    records: list[dict[str, Any]] = []
    feats: dict[str, Features | None] = {}
    for run in all_runs:
        try:
            d, f = decide(run)
        except Exception as exc:  # parsing failure -> conservative
            d, f = Decision(LICENSE, reasons=[f"덱 해석 실패: {type(exc).__name__}: {exc}"], licenses=["device"]), None
        feats[run.run_id] = f
        records.append({
            "run_id": run.run_id,
            "project": run.project,
            "node": run.node,
            "tool": run.tool,
            "label": run.label,
            "deck": run.deck_path,
            "params": run.params,
            "category": d.category,
            "base_category": d.base_category or d.category,
            "device_type": d.device_type,
            "dimension": d.dimension,
            "reasons": d.reasons,
            "blocking": d.blocking,
            "caveats": d.caveats,
            "licenses": d.licenses,
            "features": d.features,
            "has_existing_result": d.has_result,
            "existing_status": run.status,
            "wall_s": run.wall_s,
            "plt": run.plt_paths,
            "unresolved_params": run.unresolved,
            "physics_group": _physics_signature(run),
            "deck_hash": run.deck_hash(),
            "sweep_electrode": _sweep_electrode(f),
            "notes": list(run.notes),
            "simtcad": {},
            "calibration": {},
            "_run": run,
        })

    seen: dict[str, str] = {}
    for rec in records:
        rec["duplicate_of"] = ""
        if rec["tool"] != "device":
            continue
        if rec["deck_hash"] in seen:
            rec["duplicate_of"] = seen[rec["deck_hash"]]
        else:
            seen[rec["deck_hash"]] = rec["run_id"]

    groups: dict[str, list[str]] = {}
    for rec in records:
        if rec["tool"] == "device":
            groups.setdefault(rec["physics_group"], []).append(rec["run_id"])
    for rec in records:
        rec["batch_size"] = len(groups.get(rec["physics_group"], []))

    jobs: list[Job] = []
    job_meta: dict[str, Any] = {}
    for rec in records:
        if rec["tool"] == "process" and rec["base_category"] in (RUN, CAVEAT):
            run = rec["_run"]
            deck_dir = out / "decks"
            deck_dir.mkdir(exist_ok=True)
            deck_path = deck_dir / (re.sub(r"[^\w.-]+", "_", rec["run_id"]) + ".fps.cmd")
            deck_path.write_text(run.deck_text, encoding="utf-8")
            rec["simtcad"] = {"converted": True, "deck": str(deck_path), "engine": "simtcad.fab.run_process_subset_deck"}
            if opts.run:
                jobs.append(Job(rec["run_id"], str(deck_path), str(out / "runs" / re.sub(r"[^\w.-]+", "_", rec["run_id"]))))
                job_meta[rec["run_id"]] = None
            continue
        if rec["tool"] != "device" or rec["base_category"] not in (RUN, CAVEAT):
            continue
        run = rec["_run"]
        f = feats[run.run_id]
        try:
            if f is None:
                raise ConversionError("특징 추출 실패")
            conv = convert(run, f, rec["device_type"], gan_ok)
        except ConversionError as exc:
            msg = str(exc)
            rec["simtcad"] = {"converted": False, "error": msg}
            if msg.startswith("GaN") and not opts.run:
                rec["notes"].append("변환 보류: " + msg)
            else:
                _escalate(rec, "SimTCAD 변환 실패: " + msg)
            continue
        deck_dir = out / "decks"
        deck_dir.mkdir(exist_ok=True)
        deck_path = deck_dir / (re.sub(r"[^\w.-]+", "_", rec["run_id"]) + ".toml")
        deck_path.write_text(conv.toml_text, encoding="utf-8")
        rec["simtcad"] = {
            "converted": True, "deck": str(deck_path), "sweep_terminal": conv.sweep_terminal,
            "sweep": list(conv.sweep), "fixed_biases": conv.fixed_biases,
            "current_electrode": conv.current_electrode, "notes": conv.notes,
            "geometry_known": conv.geometry_known,
        }
        if not conv.geometry_known:
            if rec["category"] == RUN:
                rec["category"] = CAVEAT
                rec["base_category"] = CAVEAT
            rec["caveats"].extend(n for n in conv.notes if n not in rec["caveats"])
        if opts.run and not rec["duplicate_of"]:
            jobs.append(Job(rec["run_id"], str(deck_path), str(out / "runs" / re.sub(r"[^\w.-]+", "_", rec["run_id"]))))
            job_meta[rec["run_id"]] = conv

    if jobs:
        results = run_jobs(jobs, workers=opts.jobs, timeout_s=opts.timeout_s)
        by_id = {r["run_id"]: r for r in records}
        for rid, res in results.items():
            rec = by_id[rid]
            rec["simtcad"].update({
                "ran": True, "ok": res.ok, "converged": res.converged,
                "elapsed_s": round(res.elapsed_s, 3), "error": res.error, "metrics": res.metrics,
                "csv": res.csv,
            })
            if not (res.ok and res.converged):
                _escalate(rec, "SimTCAD 실패: " + (res.error or "수렴하지 않음"))
                continue
            if rec["plt"] and rec["has_existing_result"]:
                from simtcad.triage.calibrate import compare
                conv = job_meta[rid]
                from simtcad.triage.convert import role_of
                want = role_of(conv.current_electrode)
                cur = res.currents.get(want)
                if cur is None:
                    cur = res.currents.get(conv.current_electrode.lower())
                if cur is None:
                    cur = res.currents.get(conv.sweep_terminal) or next(iter(res.currents.values()), [])
                try:
                    rec["calibration"] = compare(rec["plt"][0], rec["sweep_electrode"], conv.current_electrode,
                                                 res.bias_values, cur, rec["device_type"])
                except Exception as exc:
                    rec["calibration"] = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
                if rec["calibration"].get("confidence") == "low":
                    rec["notes"].append("commercial TCAD 결과와 일치도가 낮음: 결과 검토 필요")
        for rec in records:
            dup = rec.get("duplicate_of")
            if dup and dup in results:
                src = by_id[dup]
                rec["simtcad"].update({"ran": False, "inherited_from": dup, "ok": src["simtcad"].get("ok"),
                                        "converged": src["simtcad"].get("converged")})
                if src["category"] == LICENSE and rec["category"] != LICENSE:
                    _escalate(rec, f"동일 덱 {dup}의 SimTCAD 실행 실패")

    summary = _summarize(records, opts, gan_ok)
    for rec in records:
        rec.pop("_run", None)

    from simtcad.triage.report import write_outputs
    files = write_outputs(out, records, summary)
    summary["files"] = files
    (out / "triage_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _summarize(records: list[dict[str, Any]], opts: TriageOptions, gan_ok: bool) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for rec in records:
        counts[rec["category"]] = counts.get(rec["category"], 0) + 1
    dev = [r for r in records if r["tool"] == "device"]
    known = [r["wall_s"] for r in dev if r["wall_s"]]
    fallback = (sum(known) / len(known)) if known else opts.default_runtime_s

    def rt(r: dict[str, Any]) -> float:
        return float(r["wall_s"]) if r["wall_s"] else fallback

    saved_s = sum(rt(r) for r in records if r["category"] in (RUN, CAVEAT))
    have_s = sum(rt(r) for r in records if r["category"] == HAVE)
    need = [r for r in records if r["category"] == LICENSE]
    need_s = sum(rt(r) for r in need)
    by_license: dict[str, dict[str, float]] = {}
    for r in need:
        for lic in r["licenses"] or ["device"]:
            e = by_license.setdefault(lic, {"runs": 0, "seat_hours": 0.0})
            e["runs"] += 1
            e["seat_hours"] += rt(r) / 3600.0
    for lic, e in by_license.items():
        seats = opts.seats.get(lic, 1)
        e["seats"] = seats
        e["queue_hours"] = round(e["seat_hours"] / max(seats, 1), 3)
        e["seat_hours"] = round(e["seat_hours"], 3)
    return {
        "input": str(opts.path),
        "mode": "run" if opts.run else "dry-run",
        "runs_total": len(records),
        "device_runs": len(dev),
        "counts": counts,
        "simtcad_share_of_device": round(len([r for r in dev if r["category"] in (RUN, CAVEAT)]) / len(dev), 4) if dev else 0.0,
        "runtime_estimate_s": {"fallback_per_run": round(fallback, 1), "source": "logs" if known else "default"},
        "seat_hours_saved_by_simtcad": round(saved_s / 3600.0, 3),
        "seat_hours_avoided_existing_results": round(have_s / 3600.0, 3),
        "seat_hours_still_needed": round(need_s / 3600.0, 3),
        "license_queue": by_license,
        "seats": opts.seats,
        "gan_support_installed": gan_ok,
        "physics_batches": len({r["physics_group"] for r in dev}),
    }
