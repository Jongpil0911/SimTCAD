#!/usr/bin/env python3
"""Benchmark SimTCAD Rust kernel (1T & multi-thread) vs Python reference solver.

Measures total wall time, Jacobian/residual assembly time, linear solve time,
and peak RSS on 2D PN diode and 2D n-MOSFET meshes (~5k, ~20k, ~80k nodes).
Saves CSV, JSON, and 300 DPI SciencePlots ['science', 'ieee'] comparison plots.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def build_target_mesh(device: str, target_nodes: int):
    from simtcad.geom import build_mosfet_2d, build_pn_diode_2d

    if device == "diode":
        # Choose (nx_half, ny) close to target_nodes with aspect ratio ~4:1
        ny = max(5, int(round(np.sqrt(target_nodes / 4.0))))
        nx = max(15, int(round(target_nodes / ny)))
        nx_half = max(8, (nx + 1) // 2)
        return build_pn_diode_2d(
            length_um=2.0, height_um=0.5, junction_um=1.0,
            Na=1e16, Nd=1e16, nx_half=nx_half, ny=ny, grade_junction=2.2,
        )
    if device == "mosfet":
        # Base MOSFET has nx_sd=10, nx_ch=24 (nx=44), ny_surf=14, ny_bulk=8, ny_ox=4 (ny=24) -> 1056 nodes
        scale = np.sqrt(target_nodes / 1056.0)
        nx_sd = max(6, int(round(10 * scale)))
        nx_ch = max(12, int(round(24 * scale)))
        ny_surf = max(8, int(round(14 * scale)))
        ny_bulk = max(5, int(round(8 * scale)))
        ny_ox = max(3, int(round(4 * scale)))
        return build_mosfet_2d(
            L_gate_um=1.0, L_sd_um=0.5, H_si_um=0.8, t_ox_nm=15.0, xj_um=0.15,
            Na_sub=1e17, Nd_sd=1e19, workfunction_shift=-0.56,
            nx_sd=nx_sd, nx_ch=nx_ch, ny_si_surf=ny_surf, ny_si_bulk=ny_bulk, ny_ox=ny_ox,
        )
    raise ValueError(device)


def run_worker(device: str, target_nodes: int, engine: str, threads: int) -> dict:
    from simtcad.constants import MaterialParams
    from simtcad.device.solver2d import DeviceSolver2D, SolverConfig

    mesh = build_target_mesh(device, target_nodes)
    mat = MaterialParams()
    cfg = SolverConfig(mobility_model="caughey_thomas", enable_srh=True, engine=engine)

    t0 = time.perf_counter()
    solver = DeviceSolver2D(mesh, mat, cfg)
    if device == "diode":
        vas = np.linspace(0.0, 0.6, 7)
        results = solver.sweep_bias("anode", vas, reset_equilibrium=True)
        metric_i = float(results[-1].currents["anode"])
    else:
        vgs = np.linspace(0.0, 1.5, 7)
        results = solver.sweep_bias("gate", vgs, fixed_biases={"drain": 0.05}, reset_equilibrium=True)
        metric_i = float(abs(results[-1].currents["drain"]))
    total_s = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "device": device,
        "target_nodes": target_nodes,
        "nodes": int(mesh.n_nodes),
        "nx": int(mesh.nx),
        "ny": int(mesh.ny),
        "engine": engine,
        "threads": threads,
        "total_s": round(total_s, 4),
        "assembly_s": round(float(solver.assembly_time_s), 4),
        "linsolve_s": round(float(solver.linear_solve_time_s), 4),
        "linsolve_count": int(solver.linear_solve_count),
        "peak_rss_mb": round(rss_mb, 1),
        "converged": bool(all(r.converged for r in results)),
        "final_current": metric_i,
        "status": "ok",
    }


def run_subprocess(device: str, target_nodes: int, engine: str, threads: int, timeout_s: int) -> dict:
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    cmd = [
        sys.executable, __file__,
        "--worker", "--device", device, "--target", str(target_nodes),
        "--engine", engine, "--threads", str(threads),
    ]
    try:
        cp = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        if cp.returncode != 0:
            return {
                "device": device, "target_nodes": target_nodes, "nodes": target_nodes,
                "engine": engine, "threads": threads, "status": f"error:{cp.returncode}",
                "error": (cp.stderr or cp.stdout).strip()[-300:],
            }
        return json.loads(cp.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {
            "device": device, "target_nodes": target_nodes, "nodes": target_nodes,
            "engine": engine, "threads": threads, "status": f"timeout>{timeout_s}s",
        }


def plot_results(rows: list[dict], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science", "ieee", "no-latex"])
    except Exception:
        pass

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    for device in ("diode", "mosfet"):
        d_rows = [r for r in ok_rows if r["device"] == device]
        if not d_rows:
            continue
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=300)
        for label, filt, marker in [
            ("Python (SuperLU)", lambda r: r["engine"] == "python", "o"),
            ("Rust (1T, faer)", lambda r: r["engine"] == "rust" and r["threads"] == 1, "s"),
            ("Rust (MT, faer)", lambda r: r["engine"] == "rust" and r["threads"] > 1, "^"),
        ]:
            pts = sorted([r for r in d_rows if filt(r)], key=lambda x: x["nodes"])
            if not pts:
                continue
            xs = [p["nodes"] for p in pts]
            ax1.loglog(xs, [p["total_s"] for p in pts], marker=marker, label=label)
            ax2.loglog(xs, [max(p["assembly_s"], 1e-4) for p in pts], marker=marker, label=label)

        ax1.set_title(f"{device.upper()} Total Time")
        ax1.set_xlabel("Mesh Nodes")
        ax1.set_ylabel("Wall Time [s]")
        ax1.grid(True, which="both", alpha=0.3)
        ax1.legend(fontsize=6)

        ax2.set_title(f"{device.upper()} Assembly Time")
        ax2.set_xlabel("Mesh Nodes")
        ax2.set_ylabel("Assembly Time [s]")
        ax2.grid(True, which="both", alpha=0.3)
        ax2.legend(fontsize=6)

        fig.tight_layout()
        fig.savefig(out_dir / f"rust_vs_python_{device}.png", dpi=300)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--device", default="diode")
    p.add_argument("--target", type=int, default=5000)
    p.add_argument("--engine", default="rust")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--sizes", default="5000,20000,80000")
    p.add_argument("--mt-threads", type=int, default=min(8, os.cpu_count() or 4))
    p.add_argument("--timeout", type=int, default=90)
    p.add_argument("--out-dir", default="results/bench")
    args = p.parse_args()

    if args.worker:
        print(json.dumps(run_worker(args.device, args.target, args.engine, args.threads)))
        return

    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for device in ("diode", "mosfet"):
        for sz in sizes:
            for engine, th in [("python", 1), ("rust", 1), ("rust", args.mt_threads)]:
                r = run_subprocess(device, sz, engine, th, args.timeout)
                rows.append(r)
                print(
                    f"{device:6s} target={sz:6d} nodes={r.get('nodes', 0):6d} "
                    f"{engine:6s}({th}T): status={r['status']:12s} "
                    f"total={r.get('total_s', '-')}s asm={r.get('assembly_s', '-')}s "
                    f"ls={r.get('linsolve_s', '-')}s rss={r.get('peak_rss_mb', '-')}MB",
                    flush=True,
                )

    (out_dir / "rust_vs_python.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    fieldnames = [
        "device", "target_nodes", "nodes", "nx", "ny", "engine", "threads",
        "total_s", "assembly_s", "linsolve_s", "linsolve_count", "peak_rss_mb",
        "converged", "final_current", "status",
    ]
    with (out_dir / "rust_vs_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    plot_results(rows, out_dir)


if __name__ == "__main__":
    main()
