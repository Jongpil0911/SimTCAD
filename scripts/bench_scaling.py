#!/usr/bin/env python3
"""Mesh-scaling performance benchmark: SimTCAD 2D vs DEVSIM 2.13.1.

For the 2D PN diode and the 2D long-channel n-MOSFET, the mesh is refined from a few
hundred to 100k+ nodes. At every size the *same* bias sweep is run by SimTCAD and by
DEVSIM on identical node coordinates, and SimTCAD is additionally run with each
available linear-solver backend (SuperLU, UMFPACK, PARDISO, GMRES/BiCGSTAB + ILU,
GMRES + AMG).

Every run executes in its own subprocess so that the peak RSS (ru_maxrss) belongs to
that run only and a per-run wall-clock timeout (--timeout) can be enforced.

Outputs (results/bench/):
  bench_<host>_<YYYYmmdd_HHMM>.csv / .json
  bench_<host>_<YYYYmmdd_HHMM>_time_vs_nodes.png
  bench_<host>_<YYYYmmdd_HHMM>_memory_vs_nodes.png
  bench_<host>_<YYYYmmdd_HHMM>_speedup.png

Example:
  python scripts/bench_scaling.py --sizes 500,1000,2000,5000,10000,20000 --threads 4
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

GPU_BACKENDS = ("cupy_spsolve", "cupy_gmres_ilu", "cupy_gmres_jacobi", "cupy_cg", "cudss")
ALL_BACKENDS = ("superlu", "umfpack", "pardiso", "gmres_ilu", "bicgstab_ilu", "gmres_amg") + GPU_BACKENDS
# gmres_amg is experimental: it failed to converge in pre-run diode and MOSFET cases.
DEFAULT_BACKENDS = tuple(b for b in ALL_BACKENDS if b != "gmres_amg")

# Bias sweeps identical to scripts/run_validation.py
DIODE_VA = (-0.5, 0.7, 25)
MOS_VG = (0.0, 2.0, 21)
MOS_VD_LIN = 0.05
MOS_VD = (0.0, 1.5, 16)
MOS_VG_CURVES = (1.0, 1.5, 2.0)
MOS_GEOM = dict(L_gate_um=1.0, L_sd_um=0.5, H_si_um=0.8, t_ox_nm=15.0, xj_um=0.15)
MOS_DOP = dict(Na_sub=1e17, Nd_sd=1e19, workfunction_shift=-0.56)


def gpu_info() -> dict:
    """Read NVIDIA device information without importing CUDA libraries."""
    cmd = ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if cp.returncode != 0:
            return {"available": False, "devices": [], "error": (cp.stderr or cp.stdout).strip()[:300]}
        devices = []
        for line in cp.stdout.strip().splitlines():
            parts = [v.strip() for v in line.split(",")]
            if len(parts) >= 4:
                devices.append({"index": parts[0], "name": ",".join(parts[1:-2]),
                                "memory_total_mb": parts[-2], "driver_version": parts[-1]})
        return {"available": bool(devices), "devices": devices,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "devices": [], "error": f"{type(exc).__name__}: {exc}"}


def ensure_devsim_math_libs() -> None:
    if os.environ.get("DEVSIM_MATH_LIBS"):
        return
    for cand in (
        "/usr/lib/x86_64-linux-gnu/liblapack.so.3:/usr/lib/x86_64-linux-gnu/libblas.so.3",
        "/usr/lib/aarch64-linux-gnu/liblapack.so.3:/usr/lib/aarch64-linux-gnu/libblas.so.3",
    ):
        if Path(cand.split(":")[0]).exists():
            os.environ["DEVSIM_MATH_LIBS"] = cand
            return


# --------------------------------------------------------------------------- meshes
def build_mesh(device: str, target: int):
    """Return the mesh of the refinement family closest to target nodes."""
    from simtcad.geom import build_mosfet_2d, build_pn_diode_2d

    best = None
    if device == "diode":
        for k in range(10, 6000):
            s = k / 10.0
            nh, ny = max(3, round(35 * s)), max(3, round(5 * s))
            m = build_pn_diode_2d(nx_half=nh, ny=ny)
            err = abs(m.n_nodes - target)
            if best is None or err < best[0]:
                best = (err, m, {"nx_half": nh, "ny": ny})
            if m.n_nodes > 2 * target:
                break
    else:
        for k in range(10, 6000):
            s = k / 20.0
            kw = dict(
                nx_sd=max(3, round(10 * s)),
                nx_ch=max(4, round(24 * s)),
                ny_si_surf=max(3, round(14 * s)),
                ny_si_bulk=max(3, round(8 * s)),
                ny_ox=max(3, round(4 * s)),
            )
            m = build_mosfet_2d(**MOS_GEOM, **MOS_DOP, **kw)
            err = abs(m.n_nodes - target)
            if best is None or err < best[0]:
                best = (err, m, kw)
            if m.n_nodes > 2 * target:
                break
    return best[1], best[2]


# --------------------------------------------------------------------------- workers
def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1024.0 if sys.platform != "darwin" else rss / (1024.0 * 1024.0)


def run_simtcad(device: str, mesh, backend: str) -> dict:
    import numpy as np

    from simtcad.constants import MaterialParams
    from simtcad.device import DeviceSolver2D, SolverConfig

    mat = MaterialParams(mu_n0=1000.0, mu_p0=400.0, tau_n=1e-7, tau_p=1e-7)
    newton = 0
    converged = True
    out: dict = {}
    t0 = time.perf_counter()
    sol = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="constant", enable_srh=True, linear_solver=backend))
    t_setup = time.perf_counter() - t0

    def acc(r):
        nonlocal newton, converged
        newton += int(r.iterations)
        converged = converged and bool(r.converged)

    if device == "diode":
        va = np.linspace(*DIODE_VA)
        acc(sol.solve_equilibrium())
        res = sol.sweep_bias("anode", va)
        for r in res:
            acc(r)
        out["iv"] = {"va": va.tolist(), "i_anode": [float(r.currents["anode"]) for r in res]}
    else:
        vg_sweep = np.linspace(*MOS_VG)
        vd_sweep = np.linspace(*MOS_VD)
        acc(sol.solve_equilibrium())
        acc(sol.solve_bias({"drain": MOS_VD_LIN}))
        res_vg = sol.sweep_bias("gate", vg_sweep, fixed_biases={"drain": MOS_VD_LIN})
        for r in res_vg:
            acc(r)
        id_vd = {}
        for vg_val in MOS_VG_CURVES:
            acc(sol.solve_equilibrium())
            for v_step in np.linspace(0.0, vg_val, 6)[1:]:
                acc(sol.solve_bias({"gate": float(v_step), "drain": 0.0}))
            res_vd = sol.sweep_bias("drain", vd_sweep, fixed_biases={"gate": vg_val})
            for r in res_vd:
                acc(r)
            id_vd[str(vg_val)] = [abs(float(r.currents["drain"])) for r in res_vd]
        out["iv"] = {
            "vg": vg_sweep.tolist(),
            "id_vg": [abs(float(r.currents["drain"])) for r in res_vg],
            "vd": vd_sweep.tolist(),
            "id_vd": id_vd,
        }
    t_total = time.perf_counter() - t0
    out.update(
        setup_time_s=t_setup,
        wall_time_s=t_total,
        newton_iterations=newton,
        linear_solves=int(sol.linear_solve_count),
        n_dof=int(sol.n_dof),
        converged=converged,
    )
    return out


def run_devsim(device: str, mesh) -> dict:
    ensure_devsim_math_libs()
    import numpy as np
    import devsim

    import run_validation as rv
    from simtcad.constants import MaterialParams

    mat = MaterialParams(mu_n0=1000.0, mu_p0=400.0, tau_n=1e-7, tau_p=1e-7)
    stats = {"newton": 0, "solves": 0, "converged": True, "neq": 0}
    orig = devsim.solve

    def counting_solve(**kw):
        kw["info"] = True
        info = orig(**kw)
        stats["solves"] += 1
        if isinstance(info, dict):
            its = info.get("iterations", 0)
            stats["newton"] += len(its) if isinstance(its, (list, tuple)) else int(its)
            stats["converged"] = stats["converged"] and bool(info.get("converged", True))
            stats["neq"] = max(stats["neq"], int(info.get("number_of_equations", 0)))
        return info

    devsim.solve = counting_solve
    out: dict = {}
    t0 = time.perf_counter()
    if device == "diode":
        va = np.linspace(*DIODE_VA)
        i = rv.run_devsim_pn_diode_2d(mesh, mat, va)
        out["iv"] = {"va": va.tolist(), "i_anode": [float(v) for v in i]}
    else:
        vg_sweep = np.linspace(*MOS_VG)
        vd_sweep = np.linspace(*MOS_VD)
        g = MOS_GEOM
        id_vg, id_vd = rv.run_devsim_mosfet_2d(
            mesh, mat, vg_sweep, MOS_VD_LIN, vd_sweep, list(MOS_VG_CURVES),
            g["L_sd_um"] * 1e-4, g["L_gate_um"] * 1e-4, g["H_si_um"] * 1e-4, g["xj_um"] * 1e-4,
            MOS_DOP["Na_sub"], MOS_DOP["Nd_sd"], MOS_DOP["workfunction_shift"],
        )
        out["iv"] = {
            "vg": vg_sweep.tolist(),
            "id_vg": [float(v) for v in id_vg],
            "vd": vd_sweep.tolist(),
            "id_vd": {str(k): [float(v) for v in arr] for k, arr in id_vd.items()},
        }
    t_total = time.perf_counter() - t0
    devsim.solve = orig
    out.update(
        setup_time_s=None,
        wall_time_s=t_total,
        newton_iterations=stats["newton"],
        linear_solves=stats["newton"],
        n_dof=stats["neq"],
        converged=stats["converged"],
        devsim_version=devsim.get_parameter(name="info")["version"],
    )
    return out


def worker_main(args) -> int:
    if os.environ.get("SIMTCAD_CPU_THREADS"):
        from simtcad.device.linsolve import configure_cpu_threads

        configure_cpu_threads(int(os.environ["SIMTCAD_CPU_THREADS"]))
    mesh, params = build_mesh(args.device, args.target)
    rec = {
        "device": args.device,
        "target_nodes": args.target,
        "nodes": int(mesh.n_nodes),
        "nx": int(mesh.nx),
        "ny": int(mesh.ny),
        "mesh_params": params,
        "code": args.code,
        "backend": args.backend if args.code == "simtcad" else "devsim",
    }
    try:
        if args.code == "simtcad":
            if args.backend in GPU_BACKENDS:
                from simtcad.device.linsolve import backend_available, LinearSolverError

                ok, detail = backend_available(args.backend)
                if not ok:
                    rec.update(status="skipped", error=detail, peak_rss_mb=_peak_rss_mb())
                    Path(args.worker_out).write_text(json.dumps(rec), encoding="utf-8")
                    return 0
                import cupy as cp

                tw = time.perf_counter()
                cp.zeros(1, dtype=cp.float64)
                cp.cuda.get_current_stream().synchronize()
                rec["gpu_warmup_s"] = time.perf_counter() - tw
                rec["gpu_device"] = detail
            rec.update(run_simtcad(args.device, mesh, args.backend))
            if args.backend in GPU_BACKENDS:
                import cupy as cp

                rec["gpu_memory_pool_total_mb"] = cp.get_default_memory_pool().total_bytes() / (1024.0 ** 2)
        else:
            rec.update(run_devsim(args.device, mesh))
        rec["status"] = "ok" if rec.get("converged", True) else "not_converged"
    except Exception as exc:  # record failure, keep going
        rec["status"] = "failed"
        rec["error"] = f"{type(exc).__name__}: {exc}"[:500]
    rec["peak_rss_mb"] = _peak_rss_mb()
    Path(args.worker_out).write_text(json.dumps(rec), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------- analysis
def max_rel_err(device: str, iv_a: dict, iv_b: dict) -> float | None:
    """Max relative I-V error of curve a vs reference curve b (same masks as run_validation)."""
    import numpy as np

    try:
        if device == "diode":
            va = np.array(iv_b["va"])
            a = np.array(iv_a["i_anode"])
            b = np.array(iv_b["i_anode"])
            m = np.abs(va) >= 0.05
            return float(np.max(np.abs(a[m] - b[m]) / np.maximum(np.abs(b[m]), 1e-30)))
        vg = np.array(iv_b["vg"])
        vd = np.array(iv_b["vd"])
        on = vg >= 0.8
        bvg = np.array(iv_b["id_vg"])
        errs = [np.abs(np.array(iv_a["id_vg"])[on] - bvg[on]) / np.maximum(bvg[on], 1e-30)]
        nz = vd >= 0.1
        for k in iv_b["id_vd"]:
            a = np.array(iv_a["id_vd"][k])
            b = np.array(iv_b["id_vd"][k])
            errs.append(np.abs(a[nz] - b[nz]) / np.maximum(b[nz], 1e-30))
        return float(np.max(np.concatenate(errs)))
    except Exception:
        return None


LABEL = {
    "devsim": "DEVSIM 2.13.1 (UMFPACK)",
    "superlu": "SimTCAD SuperLU (default)",
    "umfpack": "SimTCAD UMFPACK",
    "pardiso": "SimTCAD PARDISO (MKL)",
    "gmres_ilu": "SimTCAD GMRES+ILU",
    "bicgstab_ilu": "SimTCAD BiCGSTAB+ILU",
    "gmres_amg": "SimTCAD GMRES+AMG (experimental)",
    "cupy_spsolve": "SimTCAD CuPy direct",
    "cupy_gmres_ilu": "SimTCAD CuPy GMRES+ILU",
    "cupy_gmres_jacobi": "SimTCAD CuPy GMRES+Jacobi",
    "cupy_cg": "SimTCAD CuPy CG",
    "cudss": "SimTCAD cuDSS",
}


def make_plots(rows: list[dict], prefix: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from simtcad.viz.plotter import apply_ieee_style

    apply_ieee_style()
    devices = [d for d in ("diode", "mosfet") if any(r["device"] == d for r in rows)]
    series = ["devsim"] + [b for b in ALL_BACKENDS if any(r["backend"] == b for r in rows)]
    markers = ["s", "o", "^", "v", "D", "x", "P", "*"]
    paths = []
    titles = {"diode": "2D PN diode", "mosfet": "2D long-channel n-MOSFET"}

    def ok_rows(dev, name):
        rr = [r for r in rows if r["device"] == dev and r["backend"] == name and r["status"] == "ok"
              and r.get("wall_time_s") is not None]
        return sorted(rr, key=lambda r: r["nodes"])

    # 1) time vs nodes
    fig, axes = plt.subplots(1, len(devices), figsize=(3.5 * len(devices), 2.8), dpi=300, squeeze=False)
    for ax, dev in zip(axes[0], devices):
        for i, name in enumerate(series):
            rr = ok_rows(dev, name)
            if rr:
                ax.loglog([r["nodes"] for r in rr], [r["wall_time_s"] for r in rr],
                          marker=markers[i % len(markers)], ms=3.5, lw=1.0, label=LABEL.get(name, name))
        ax.set_xlabel("Mesh nodes")
        ax.set_ylabel("Wall time [s]")
        ax.set_title(titles[dev])
        ax.grid(True, which="both", lw=0.3, alpha=0.5)
        ax.legend(fontsize=5)
    fig.tight_layout()
    p = prefix.with_name(prefix.name + "_time_vs_nodes.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    paths.append(str(p))

    # 2) memory vs nodes
    fig, axes = plt.subplots(1, len(devices), figsize=(3.5 * len(devices), 2.8), dpi=300, squeeze=False)
    for ax, dev in zip(axes[0], devices):
        for i, name in enumerate(series):
            rr = sorted([r for r in rows if r["device"] == dev and r["backend"] == name and r.get("peak_rss_mb")
                         and r.get("nodes")], key=lambda r: r["nodes"])
            if rr:
                ax.loglog([r["nodes"] for r in rr], [r["peak_rss_mb"] for r in rr],
                          marker=markers[i % len(markers)], ms=3.5, lw=1.0, label=LABEL.get(name, name))
        ax.set_xlabel("Mesh nodes")
        ax.set_ylabel("Peak RSS [MB]")
        ax.set_title(titles[dev])
        ax.grid(True, which="both", lw=0.3, alpha=0.5)
        ax.legend(fontsize=5)
    fig.tight_layout()
    p = prefix.with_name(prefix.name + "_memory_vs_nodes.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    paths.append(str(p))

    # 3) speedup ratios
    fig, axes = plt.subplots(1, len(devices), figsize=(3.5 * len(devices), 2.8), dpi=300, squeeze=False)
    for ax, dev in zip(axes[0], devices):
        ds = {r["nodes"]: r["wall_time_s"] for r in ok_rows(dev, "devsim")}
        sl = {r["nodes"]: r["wall_time_s"] for r in ok_rows(dev, "superlu")}
        ot = [s for s in series if s != "devsim"]
        for i, name in enumerate(ot):
            rr = ok_rows(dev, name)
            pts = [(r["nodes"], ds[r["nodes"]] / r["wall_time_s"]) for r in rr if r["nodes"] in ds]
            if pts:
                ax.semilogx([a for a, _ in pts], [b for _, b in pts], marker=markers[(i + 1) % len(markers)],
                            ms=3.5, lw=1.0, label=f"DEVSIM / {LABEL.get(name, name)}")
        for i, name in enumerate([s for s in ot if s != "superlu"]):
            rr = ok_rows(dev, name)
            pts = [(r["nodes"], sl[r["nodes"]] / r["wall_time_s"]) for r in rr if r["nodes"] in sl]
            if pts:
                ax.semilogx([a for a, _ in pts], [b for _, b in pts], marker=markers[(i + 3) % len(markers)],
                            ms=3.0, lw=0.8, ls="--", label=f"SuperLU / {LABEL.get(name, name)}")
        ax.axhline(1.0, color="k", lw=0.6, ls=":")
        ax.set_xlabel("Mesh nodes")
        ax.set_ylabel("Speedup ratio (>1: faster)")
        ax.set_title(titles[dev])
        ax.grid(True, which="both", lw=0.3, alpha=0.5)
        ax.legend(fontsize=4.5, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False)
    fig.tight_layout()
    p = prefix.with_name(prefix.name + "_speedup.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    paths.append(str(p))
    return paths


CSV_FIELDS = [
    "device", "target_nodes", "nodes", "nx", "ny", "n_dof", "code", "backend", "status",
    "wall_time_s", "setup_time_s", "newton_iterations", "time_per_newton_ms",
    "peak_rss_mb", "max_rel_err_vs_devsim", "max_rel_err_vs_superlu", "speedup_devsim_over_this",
    "converged", "threads", "error", "gpu_warmup_s", "gpu_memory_pool_total_mb",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="500,1000,2000,5000,10000,20000,50000,100000",
                    help="comma-separated target node counts")
    ap.add_argument("--max-nodes", type=int, default=150000, help="skip sizes above this node count")
    ap.add_argument("--threads", type=int, default=1, help="threads for BLAS/OpenMP/MKL")
    ap.add_argument("--timeout", type=float, default=1800.0, help="per-run wall-clock timeout [s]")
    ap.add_argument("--devices", default="diode,mosfet")
    ap.add_argument("--backends", default=",".join(DEFAULT_BACKENDS),
                    help="SimTCAD linear backends to test (unavailable ones are recorded as skipped; experimental gmres_amg must be requested explicitly)")
    ap.add_argument("--skip-devsim", action="store_true")
    ap.add_argument("--parallel-sweeps", "--parallel_sweeps", type=int, default=1, metavar="N",
                    help="run N independent device/mesh/backend sweeps concurrently (default 1). "
                         "Use 1 for uncontended timing; parallel mode reduces total throughput time.")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="do not run simulations; build outputs from existing <out-dir>/_worker JSON files")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "bench"))
    ap.add_argument("--tag", default="", help="optional suffix for output file names")
    # worker args
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--device", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--target", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--code", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--backend", default="superlu", help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        return worker_main(args)

    if args.threads < 1 or args.parallel_sweeps < 1:
        ap.error("--threads and --parallel-sweeps must be >= 1")
    from simtcad.device.linsolve import configure_cpu_threads

    configure_cpu_threads(args.threads)
    ensure_devsim_math_libs()

    from simtcad.device.linsolve import backend_available, normalize_backend

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    prefix = out_dir / f"bench_{host}_{stamp}{('_' + args.tag) if args.tag else ''}"
    tmp_dir = out_dir / "_worker"
    tmp_dir.mkdir(exist_ok=True)

    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    sizes = [s for s in sizes if s <= args.max_nodes]
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    backends = []
    for token in args.backends.split(","):
        token = token.strip()
        if not token:
            continue
        expanded = (list(GPU_BACKENDS[:3]) + ["cudss"] if token == "gpu" else
                    list(DEFAULT_BACKENDS) if token == "cpu" else [normalize_backend(token)])
        for b in expanded:
            if b not in backends:
                backends.append(b)
    avail = {b: backend_available(b) for b in backends}

    meta = {
        "host": host,
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "threads": args.threads,
        "parallel_sweeps": args.parallel_sweeps,
        "gpu": gpu_info(),
        "thread_environment": {v: os.environ.get(v) for v in THREAD_VARS},
        "timeout_s": args.timeout,
        "sizes": sizes,
        "max_nodes": args.max_nodes,
        "backends": {b: {"available": a, "detail": d} for b, (a, d) in avail.items()},
        "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                     capture_output=True, text=True).stdout.strip(),
        "notes": {
            "wall_time_s": "SimTCAD: solver construction + equilibrium + all bias points. "
                           "DEVSIM: mesh creation + equation setup + equilibrium + all bias points.",
            "time_per_newton_ms": "wall_time_s / newton_iterations (includes assembly).",
            "peak_rss_mb": "ru_maxrss of the isolated worker process (includes interpreter + imports).",
            "max_rel_err_vs_devsim": "max |I - I_DEVSIM| / |I_DEVSIM| with the run_validation masks "
                                     "(diode |Va|>=0.05 V; MOSFET Id-Vg Vg>=0.8 V and Id-Vd Vd>=0.1 V).",
        },
    }
    try:
        import numpy
        import scipy

        meta["numpy"] = numpy.__version__
        meta["scipy"] = scipy.__version__
    except Exception:
        pass

    rows: list[dict] = []
    jobs = []
    for dev in devices:
        for size in sizes:
            if not args.skip_devsim:
                jobs.append((dev, size, "devsim", "devsim"))
            for b in backends:
                jobs.append((dev, size, "simtcad", b))

    print(f"[bench] host={host} threads={args.threads} jobs={len(jobs)} -> {prefix}", flush=True)
    if "gmres_amg" in backends:
        print("[bench] warning: gmres_amg is experimental and often fails to converge", flush=True)
    if args.aggregate_only:
        meta["aggregated_from_workers"] = True
        meta["git_commit_at_aggregation"] = meta.pop("git_commit")
        for dev, size, code, backend in jobs:
            wout = tmp_dir / f"{dev}_{size}_{code}_{backend}.json"
            if wout.exists():
                try:
                    rec = json.loads(wout.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                rec.setdefault("threads", args.threads)
                rows.append(rec)
            else:
                log = tmp_dir / f"{dev}_{size}_{code}_{backend}.log"
                if log.exists():
                    rows.append({"device": dev, "target_nodes": size, "code": code, "backend": backend,
                                 "status": "incomplete", "threads": args.threads,
                                 "error": f"no completed worker result; see {log.name}"})
        jobs = []
        if not rows:
            raise SystemExit(f"no worker results found in {tmp_dir}")
    def execute(job):
        dev, size, code, backend = job
        if code == "simtcad" and not avail[backend][0]:
            return {"device": dev, "target_nodes": size, "code": code, "backend": backend,
                    "status": "skipped", "error": avail[backend][1], "threads": args.threads}
        wout = tmp_dir / f"{dev}_{size}_{code}_{backend}.json"
        if wout.exists():
            wout.unlink()
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--device", dev,
               "--target", str(size), "--code", code, "--backend", backend, "--worker-out", str(wout)]
        log = tmp_dir / f"{dev}_{size}_{code}_{backend}.log"
        t0 = time.perf_counter()
        with open(log, "w") as lf:
            try:
                cp = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=args.timeout, cwd=ROOT)
                rc = cp.returncode
                timed_out = False
            except subprocess.TimeoutExpired:
                rc, timed_out = None, True
        elapsed = time.perf_counter() - t0
        if wout.exists():
            rec = json.loads(wout.read_text(encoding="utf-8"))
        else:
            rec = {"device": dev, "target_nodes": size, "code": code, "backend": backend,
                   "status": "timeout" if timed_out else "crashed",
                   "error": f"timeout after {args.timeout}s" if timed_out else f"exit code {rc}; see {log.name}"}
        if timed_out:
            rec["status"] = "timeout"
            rec["error"] = f"timeout after {args.timeout}s"
        rec["threads"] = args.threads
        rec["process_wall_s"] = elapsed
        return rec

    def report_record(rec):
        if rec["status"] == "skipped":
            print(f"[bench] {rec['device']:6s} target={rec['target_nodes']:7d} {rec['backend']:12s} skipped: "
                  f"{rec.get('error', '')}", flush=True)
            return
        wt = rec.get("wall_time_s")
        print(f"[bench] {rec['device']:6s} target={rec['target_nodes']:7d} nodes={str(rec.get('nodes', '-')):>7} "
              f"{rec['code']:8s} {rec['backend']:12s} {rec['status']:13s} t={'-' if wt is None else round(wt, 3)} "
              f"newton={rec.get('newton_iterations', '-')} rss={round(rec.get('peak_rss_mb', 0) or 0, 1)}MB",
              flush=True)

    batch_start = time.perf_counter()
    if args.parallel_sweeps > 1 and jobs:
        from concurrent.futures import ThreadPoolExecutor

        print(f"[bench] parallel sweeps={args.parallel_sweeps}, threads per sweep={args.threads}; "
              "timings may be affected by concurrent CPU/GPU/memory use", flush=True)
        executor = ThreadPoolExecutor(max_workers=args.parallel_sweeps)
        try:
            futures = [executor.submit(execute, job) for job in jobs]
            for f in futures:
                f.add_done_callback(lambda done: report_record(done.result())
                                    if not done.cancelled() and done.exception() is None else None)
            rows.extend(f.result() for f in futures)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    else:
        for job in jobs:
            rec = execute(job)
            rows.append(rec)
            report_record(rec)
    if not args.aggregate_only:
        meta["batch_wall_time_s"] = time.perf_counter() - batch_start

    ref_ds = {(r["device"], r["target_nodes"]): r for r in rows if r["code"] == "devsim" and r["status"] == "ok"}
    ref_sl = {(r["device"], r["target_nodes"]): r for r in rows
              if r["code"] == "simtcad" and r["backend"] == "superlu" and r["status"] == "ok"}
    for r in rows:
        key = (r["device"], r["target_nodes"])
        r["max_rel_err_vs_devsim"] = None
        r["max_rel_err_vs_superlu"] = None
        if r.get("status") in ("ok", "not_converged") and "iv" in r:
            if key in ref_ds and r is not ref_ds[key]:
                r["max_rel_err_vs_devsim"] = max_rel_err(r["device"], r["iv"], ref_ds[key]["iv"])
            if key in ref_sl and r is not ref_sl[key]:
                r["max_rel_err_vs_superlu"] = max_rel_err(r["device"], r["iv"], ref_sl[key]["iv"])
        n_it = r.get("newton_iterations")
        r["time_per_newton_ms"] = (1000.0 * r["wall_time_s"] / n_it) if (n_it and r.get("wall_time_s")) else None
        if r.get("status") == "ok" and key in ref_ds and r.get("wall_time_s"):
            r["speedup_devsim_over_this"] = ref_ds[key]["wall_time_s"] / r["wall_time_s"]
        else:
            r["speedup_devsim_over_this"] = None

    csv_path = prefix.with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    plots = make_plots(rows, prefix)
    json_path = prefix.with_suffix(".json")
    json_path.write_text(json.dumps({"meta": meta, "plots": plots, "rows": rows}, indent=2), encoding="utf-8")
    print(f"[bench] wrote {csv_path}")
    print(f"[bench] wrote {json_path}")
    for p in plots:
        print(f"[bench] wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
