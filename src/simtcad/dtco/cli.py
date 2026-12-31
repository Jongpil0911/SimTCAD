"""CLI handlers for simtcad dtco fit and simtcad dtco ring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from simtcad.device.analytic import extract_mosfet_metrics
from simtcad.dtco.bsim4 import BSIM4ModelCard, fit_bsim4
from simtcad.dtco.circuits import (
    analytic_inverter_vm,
    simulate_inverter_transient,
    simulate_inverter_vtc,
    simulate_ring_oscillator,
)
from simtcad.dtco.plots import plot_bsim4_fit, plot_cmos_circuits
from simtcad.dtco.tcad_extract import MOSFETDataset, simulate_mosfet_dataset


def register_dtco_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Attach the dtco subcommand group to the main CLI parser."""
    p_dtco = subparsers.add_parser(
        "dtco",
        help="DTCO flow: extract BSIM4 compact models from SimTCAD and run ngspice circuits",
    )
    dtco_sub = p_dtco.add_subparsers(dest="dtco_cmd", required=True)

    p_fit = dtco_sub.add_parser(
        "fit",
        help="Fit BSIM4 (level=54) model cards from a SimTCAD result directory or built-in preset",
    )
    p_fit.add_argument(
        "source",
        help="Result directory containing dataset_*.json, a dataset JSON file, or 'preset' to simulate NMOS+PMOS",
    )
    p_fit.add_argument("-o", "--output", default="results/dtco", help="Output directory for model cards and reports")
    p_fit.add_argument("--polarity", choices=["nmos", "pmos", "both"], default="both")
    p_fit.add_argument("--max-nfev", type=int, default=60, help="Max least-squares evaluations")
    p_fit.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots")

    p_ring = dtco_sub.add_parser(
        "ring",
        help="Run CMOS inverter and N-stage ring oscillator in ngspice using fitted BSIM4 models",
    )
    p_ring.add_argument("--stages", type=int, default=5, help="Odd number of ring oscillator stages (default: 5)")
    p_ring.add_argument("--models-dir", default="results/dtco", help="Directory containing nmos_bsim4.json and pmos_bsim4.json")
    p_ring.add_argument("-o", "--output", default=None, help="Output directory (defaults to --models-dir)")
    p_ring.add_argument("--vdd", type=float, default=1.8, help="Supply voltage [V]")
    p_ring.add_argument("--wn-um", type=float, default=2.0, help="NMOS width [um]")
    p_ring.add_argument("--wp-um", type=float, default=4.0, help="PMOS width [um]")
    p_ring.add_argument("--l-um", type=float, default=1.0, help="Gate length [um]")
    p_ring.add_argument("--cload-ff", type=float, default=10.0, help="Per-stage load capacitance [fF]")
    p_ring.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots")

    return p_dtco


def run_dtco_cli(args: argparse.Namespace) -> int:
    """Dispatch simtcad/simtcad dtco subcommands."""
    if args.dtco_cmd == "fit":
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        src = args.source
        datasets: list[MOSFETDataset] = []

        if src == "preset":
            pols = ["nmos", "pmos"] if args.polarity == "both" else [args.polarity]
            for pol in pols:
                ds = simulate_mosfet_dataset(pol)  # type: ignore[arg-type]
                ds.save(out_dir)
                datasets.append(ds)
        else:
            p = Path(src)
            if p.is_file():
                datasets.append(MOSFETDataset.load(p))
            elif p.is_dir():
                if args.polarity == "both":
                    for pol in ["nmos", "pmos"]:
                        fp = p / f"dataset_{pol}.json"
                        if fp.exists():
                            datasets.append(MOSFETDataset.load(fp))
                else:
                    datasets.append(MOSFETDataset.load(p, polarity=args.polarity))
                if not datasets:
                    raise FileNotFoundError(f"No dataset_*.json files found in {p}")
            else:
                raise FileNotFoundError(f"DTCO source not found: {src}")

        summaries: dict[str, Any] = {}
        for ds in datasets:
            fit = fit_bsim4(ds, max_nfev=args.max_nfev)
            fit.model.save(out_dir / f"{ds.polarity}_bsim4.lib")
            fit.model.save(out_dir / f"{ds.polarity}_bsim4.json")
            summary = fit.summary_dict()
            (out_dir / f"{ds.polarity}_fit_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            if not args.no_plots:
                plot_bsim4_fit(ds, fit, out_dir / f"bsim4_{ds.polarity}_fit.png")
            summaries[ds.polarity] = summary

        print(json.dumps(summaries, indent=2))
        return 0

    if args.dtco_cmd == "ring":
        models_dir = Path(args.models_dir)
        out_dir = Path(args.output) if args.output else models_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        nmos = BSIM4ModelCard.from_json(models_dir / "nmos_bsim4.json")
        pmos = BSIM4ModelCard.from_json(models_dir / "pmos_bsim4.json")

        vth_n: float | None = None
        vth_p: float | None = None
        if (models_dir / "dataset_nmos.json").exists():
            ds_n = MOSFETDataset.load(models_dir, "nmos")
            vth_n = extract_mosfet_metrics(
                np.asarray(ds_n.id_vg_low_vd["vg"]),
                np.asarray(ds_n.id_vg_low_vd["id_A_per_cm"]),
                abs(float(ds_n.id_vg_low_vd["vd"])),
            ).vth_extrap
        if (models_dir / "dataset_pmos.json").exists():
            ds_p = MOSFETDataset.load(models_dir, "pmos")
            vth_p = -extract_mosfet_metrics(
                -np.asarray(ds_p.id_vg_low_vd["vg"]),
                -np.asarray(ds_p.id_vg_low_vd["id_A_per_cm"]),
                abs(float(ds_p.id_vg_low_vd["vd"])),
            ).vth_extrap

        wn_m = args.wn_um * 1e-6
        wp_m = args.wp_um * 1e-6
        l_m = args.l_um * 1e-6
        cload_f = args.cload_ff * 1e-15

        vtc = simulate_inverter_vtc(nmos, pmos, vdd=args.vdd, wn_m=wn_m, wp_m=wp_m, l_m=l_m)
        avm = analytic_inverter_vm(vtc, nmos, pmos, vth_n=vth_n, vth_p=vth_p)
        tran = simulate_inverter_transient(
            nmos, pmos, vdd=args.vdd, wn_m=wn_m, wp_m=wp_m, l_m=l_m, cload_f=cload_f,
        )
        ro = simulate_ring_oscillator(
            nmos, pmos, stages=args.stages, vdd=args.vdd, wn_m=wn_m, wp_m=wp_m,
            l_m=l_m, cload_f=cload_f, t_pd_inv_s=tran.t_pd_s,
        )

        if not args.no_plots:
            plot_cmos_circuits(vtc, avm, tran, ro, out_dir / f"cmos_inverter_ro_{args.stages}stage.png")

        report = {
            "inverter_vtc": vtc.summary_dict(),
            "analytic_vm": avm.summary_dict(),
            "inverter_transient": tran.summary_dict(),
            "ring_oscillator": ro.summary_dict(),
        }
        (out_dir / f"circuit_summary_{args.stages}stage.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2))
        return 0

    raise ValueError(f"Unknown dtco subcommand: {args.dtco_cmd}")
