"""Parallel execution of converted SimTCAD decks with timeouts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

_WORKER = r'''
import json, sys, time
from simtcad.flow import run_deck_file
deck, out = sys.argv[1], sys.argv[2]
t0 = time.perf_counter()
try:
  if deck.endswith(".fps.cmd") or deck.endswith(".fps"):
    import csv, os
    from simtcad.fab import run_process_subset_deck
    from pathlib import Path as _P
    po = run_process_subset_deck(_P(deck).read_text(encoding="utf-8", errors="replace"))
    metrics = {}
    for tag, m in (po.extracted or {}).items():
        if isinstance(m, dict):
            for k, v in m.items():
                if isinstance(v, (int, float)) and v is not None:
                    metrics[f"{tag}.{k}"] = float(v)
    metrics["dimension"] = float(po.dimension)
    od = _P(out) / _P(deck).name.split(".")[0]
    od.mkdir(parents=True, exist_ok=True)
    csv_path = od / "process_profile.csv"
    st = po.state_1d
    if st is not None:
        with csv_path.open("w", newline="") as fh:
            w = csv.writer(fh)
            names = sorted(st.species_cm3)
            w.writerow(["depth_um", "net_doping_cm3"] + names)
            net = st.net_doping() if hasattr(st, "net_doping") else st.doping_cm3
            for i in range(len(st.z_um)):
                w.writerow([f"{st.z_um[i]:.6g}", f"{net[i]:.6e}"] + [f"{st.species_cm3[nm][i]:.6e}" for nm in names])
    ok = st is not None or po.state_2d is not None
    print("TRIAGE_RESULT " + json.dumps({"ok": ok, "warnings": po.warnings, "nodes": [{"converged": ok, "metrics": metrics,
          "csv": str(csv_path), "bias_terminal": "depth", "bias_values": [], "currents": {}}],
          "elapsed_s": time.perf_counter() - t0}))
    sys.exit(0)
  res = run_deck_file(deck, output_root=out)
  nodes = [{"converged": n.converged, "metrics": n.metrics, "csv": n.csv_path,
            "bias_terminal": n.bias_terminal, "bias_values": n.bias_values,
            "currents": n.currents} for n in res.nodes]
  print("TRIAGE_RESULT " + json.dumps({"ok": True, "nodes": nodes, "elapsed_s": time.perf_counter() - t0}))
except Exception as exc:
    print("TRIAGE_RESULT " + json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_s": time.perf_counter() - t0}))
'''


@dataclass
class Job:
    run_id: str
    deck: str
    out_dir: str


@dataclass
class JobResult:
    run_id: str
    ok: bool
    converged: bool = False
    elapsed_s: float = 0.0
    error: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    csv: str = ""
    bias_terminal: str = ""
    bias_values: list[float] = field(default_factory=list)
    currents: dict[str, list[float]] = field(default_factory=dict)


def run_jobs(jobs: list[Job], workers: int = 1, timeout_s: float = 600.0) -> dict[str, JobResult]:
    env = dict(os.environ)
    src_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = src_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    def one(job: Job) -> JobResult:
        Path(job.out_dir).mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _WORKER, job.deck, job.out_dir],
                capture_output=True, text=True, timeout=timeout_s, env=env,
            )
        except subprocess.TimeoutExpired:
            return JobResult(job.run_id, False, error=f"시간 초과({timeout_s:.0f} s)", elapsed_s=time.perf_counter() - t0)
        payload: dict[str, Any] | None = None
        for line in proc.stdout.splitlines():
            if line.startswith("TRIAGE_RESULT "):
                payload = json.loads(line[len("TRIAGE_RESULT "):])
        if payload is None:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            return JobResult(job.run_id, False, error=f"프로세스 비정상 종료(rc={proc.returncode}): " + " | ".join(tail),
                             elapsed_s=time.perf_counter() - t0)
        if not payload.get("ok"):
            return JobResult(job.run_id, False, error=payload.get("error", "unknown"), elapsed_s=payload.get("elapsed_s", 0.0))
        nodes = payload["nodes"]
        conv = bool(nodes) and all(n["converged"] for n in nodes)
        n0 = nodes[0] if nodes else {}
        return JobResult(job.run_id, True, conv, payload.get("elapsed_s", 0.0),
                         "" if conv else "Newton 수렴 실패 지점 있음",
                         n0.get("metrics", {}), n0.get("csv", ""), n0.get("bias_terminal", ""),
                         n0.get("bias_values", []), n0.get("currents", {}))

    results: dict[str, JobResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for r in pool.map(one, jobs):
            results[r.run_id] = r
    return results
