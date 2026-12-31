"""CLI handler for 'simtcad mixed <netlist>'."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from simtcad.mixedmode.netlist import parse_netlist_file


def register_mixed_subparser(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "mixed",
        help="Run a mixed-mode (TCAD device + SPICE-like circuit) netlist simulation",
    )
    p.add_argument("netlist", help="Path to mixed-mode SPICE-like netlist (.cir / .sp)")
    p.add_argument("-o", "--output", default="results/mixedmode", help="Output directory for CSV/JSON results")


def run_mixed_cli(args: argparse.Namespace) -> int:
    netlist_path = Path(args.netlist)
    if not netlist_path.exists():
        raise FileNotFoundError(f"Netlist not found: {netlist_path}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    parsed = parse_netlist_file(netlist_path)
    ckt = parsed.circuit
    summary: dict[str, Any] = {"title": parsed.title, "netlist": str(netlist_path), "analyses": []}

    for idx, ana in enumerate(parsed.analyses):
        kind = ana["kind"]
        if kind == "op":
            res = ckt.solve_dc()
            summary["analyses"].append({
                "kind": "op",
                "converged": res.converged,
                "outer_iters": res.outer_iters,
                "residual_norm": res.residual_norm,
                "wall_time_s": res.wall_time_s,
                "node_voltages": res.node_voltages,
                "branch_currents": res.branch_currents,
                "device_currents": res.device_currents,
            })
        elif kind == "dc":
            start, stop, step = ana["start"], ana["stop"], ana["step"]
            n_pts = max(2, int(round(abs(stop - start) / abs(step))) + 1)
            vals = np.linspace(start, stop, n_pts)
            res = ckt.dc_sweep(ana["source"], vals)
            csv_path = out_dir / f"dc_sweep_{idx}.csv"
            nodes = sorted(res.node_voltages.keys())
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow([ana["source"]] + [f"V({n})" for n in nodes])
                for k in range(len(res.sweep_values)):
                    w.writerow([res.sweep_values[k]] + [res.node_voltages[n][k] for n in nodes])
            summary["analyses"].append({
                "kind": "dc",
                "source": ana["source"],
                "n_points": len(res.sweep_values),
                "converged": res.converged,
                "wall_time_s": res.wall_time_s,
                "csv": str(csv_path),
            })
        elif kind == "tran":
            res = ckt.solve_transient(
                t_end=ana["t_end"],
                dt=ana["dt"],
                method=ana["method"],
                adaptive=ana["adaptive"],
            )
            csv_path = out_dir / f"transient_{idx}.csv"
            nodes = sorted(res.node_voltages.keys())
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["time_s"] + [f"V({n})" for n in nodes])
                for k in range(len(res.time)):
                    w.writerow([res.time[k]] + [res.node_voltages[n][k] for n in nodes])
            summary["analyses"].append({
                "kind": "tran",
                "method": res.method,
                "n_steps": res.n_steps,
                "n_rejected": res.n_rejected,
                "converged": res.converged,
                "wall_time_s": res.wall_time_s,
                "csv": str(csv_path),
            })

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0
