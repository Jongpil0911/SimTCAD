"""Workbench-lite experiment runner (simtcad.flow) supporting TOML and native .otd/.ots decks.

Supports:
  - TOML decks with [sweep] parameter matrices (Cartesian product of sweep lists)
  - Native .otd device decks with @param@ workbench substitution
  - Structured JSON + CSV result storage for visualization, AI design agent, and MCP tools
"""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import itertools
import json
from pathlib import Path
import time
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
import warnings
from typing import Any
import numpy as np

from simtcad.constants import MaterialParams
from simtcad.deck.parser import parse_device_deck, parse_structure_deck
from simtcad.device.analytic import extract_diode_ideality, extract_hemt_metrics, extract_mosfet_metrics
from simtcad.device.ac import ACSolver2D, build_mos_capacitor_2d
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig, SolverResult
from simtcad.device.transient import (
    ConstantWaveform,
    PiecewiseLinearWaveform,
    PulseWaveform,
    RampWaveform,
    TransientConfig,
    TransientSolver2D,
    TrapSpec,
)
from simtcad.geom.mesh2d import (
    Mesh2D,
    build_gan_hemt_dmode_2d,
    build_gan_hemt_pgate_2d,
    build_mosfet_2d,
    build_pn_diode_2d,
)


@dataclass
class FlowNodeResult:
    node_id: str
    params: dict[str, Any]
    device_type: str
    bias_terminal: str
    bias_values: list[float]
    currents: dict[str, list[float]]
    metrics: dict[str, float]
    converged: bool
    elapsed_s: float
    csv_path: str = ""
    last_state: SolverResult | None = field(default=None, repr=False)
    fields_path: str = ""
    mesh_stats: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)


@dataclass
class FlowRunResult:
    project_name: str
    deck_path: str
    output_dir: str
    nodes: list[FlowNodeResult]
    manifest_path: str
    failures: list[dict[str, Any]] = field(default_factory=list)


def _build_mesh_from_spec(device_type: str, spec: dict[str, Any]) -> Mesh2D:
    if device_type == "pn_diode":
        return build_pn_diode_2d(
            length_um=float(spec.get("length_um", 2.0)),
            height_um=float(spec.get("height_um", 0.5)),
            junction_um=float(spec.get("junction_um", 1.0)),
            Na=float(spec.get("Na", 1.0e16)),
            Nd=float(spec.get("Nd", 1.0e16)),
            nx_half=int(spec.get("nx_half", 30)),
            ny=int(spec.get("ny", 5)),
            width_cm=float(spec.get("width_cm", 1.0)),
        )
    if device_type == "mosfet":
        return build_mosfet_2d(
            L_gate_um=float(spec.get("L_gate_um", 1.0)),
            L_sd_um=float(spec.get("L_sd_um", 0.5)),
            H_si_um=float(spec.get("H_si_um", 0.8)),
            t_ox_nm=float(spec.get("t_ox_nm", 15.0)),
            xj_um=float(spec.get("xj_um", 0.15)),
            Na_sub=float(spec.get("Na_sub", 1.0e17)),
            Nd_sd=float(spec.get("Nd_sd", 1.0e19)),
            workfunction_shift=float(spec.get("workfunction_shift", 0.0)),
            width_cm=float(spec.get("width_cm", 1.0)),
            nx_sd=int(spec.get("nx_sd", 10)),
            nx_ch=int(spec.get("nx_ch", 24)),
            ny_si_surf=int(spec.get("ny_si_surf", 14)),
            ny_si_bulk=int(spec.get("ny_si_bulk", 8)),
            ny_ox=int(spec.get("ny_ox", 4)),
            doping_profile=str(spec.get("doping_profile", "box")),
        )
    if device_type in ("gan_hemt", "gan_hemt_dmode"):
        return build_gan_hemt_dmode_2d(
            L_g_um=float(spec.get("L_g_um", spec.get("L_gate_um", 1.0))),
            L_sg_um=float(spec.get("L_sg_um", 0.8)),
            L_gd_um=float(spec.get("L_gd_um", 2.0)),
            L_ohmic_um=float(spec.get("L_ohmic_um", 0.3)),
            al_fraction=float(spec.get("al_fraction", 0.25)),
            t_bar_nm=float(spec.get("t_bar_nm", 22.0)),
            t_aln_nm=float(spec.get("t_aln_nm", 0.0)),
            t_cap_nm=float(spec.get("t_cap_nm", 0.0)),
            H_ch_nm=float(spec.get("H_ch_nm", 150.0)),
            H_buf_nm=float(spec.get("H_buf_nm", 800.0)),
            Nd_ch=float(spec.get("Nd_ch", 1.0e15)),
            Nd_sd=float(spec.get("Nd_sd", 1.0e19)),
            N_trap_buf=float(spec.get("N_trap_buf", 1.0e17)),
            E_trap_buf_from_Ev=float(spec.get("E_trap_buf_from_Ev", 0.9)),
            gate_workfunction_eV=float(spec.get("gate_workfunction_eV", 5.15)),
            gate_barrier_eV=float(spec["gate_barrier_eV"]) if "gate_barrier_eV" in spec else None,
            polarization_scale=float(spec.get("polarization_scale", 1.0)),
            surface_donor_conc=float(spec.get("surface_donor_conc", 5.0e13)),
            surface_donor_energy_eV=float(spec.get("surface_donor_energy_eV", 1.4)),
            mu_2deg=float(spec.get("mu_2deg", 1500.0)),
            T=float(spec.get("T", 300.0)),
            width_cm=float(spec.get("width_cm", 1.0)),
            nx_ohmic=int(spec.get("nx_ohmic", 5)),
            nx_sg=int(spec.get("nx_sg", 10)),
            nx_g=int(spec.get("nx_g", 16)),
            nx_gd=int(spec.get("nx_gd", 14)),
            ny_buf=int(spec.get("ny_buf", 10)),
            ny_ch=int(spec.get("ny_ch", 24)),
            ny_bar=int(spec.get("ny_bar", 10)),
        )
    if device_type == "gan_hemt_pgate":
        return build_gan_hemt_pgate_2d(
            L_g_um=float(spec.get("L_g_um", spec.get("L_gate_um", 1.2))),
            L_sg_um=float(spec.get("L_sg_um", 1.0)),
            L_gd_um=float(spec.get("L_gd_um", 2.0)),
            L_ohmic_um=float(spec.get("L_ohmic_um", 0.3)),
            al_fraction=float(spec.get("al_fraction", 0.16)),
            t_bar_nm=float(spec.get("t_bar_nm", 14.0)),
            t_pgan_nm=float(spec.get("t_pgan_nm", 80.0)),
            Na_pgan=float(spec.get("Na_pgan", 1.5e19)),
            E_A_mg=float(spec.get("E_A_mg", 0.17)),
            H_ch_nm=float(spec.get("H_ch_nm", 150.0)),
            H_buf_nm=float(spec.get("H_buf_nm", 800.0)),
            Nd_ch=float(spec.get("Nd_ch", 1.0e15)),
            Nd_sd=float(spec.get("Nd_sd", 1.0e19)),
            N_trap_buf=float(spec.get("N_trap_buf", 1.0e17)),
            E_trap_buf_from_Ev=float(spec.get("E_trap_buf_from_Ev", 0.9)),
            gate_kind=str(spec.get("gate_kind", "ohmic")),
            gate_workfunction_eV=float(spec.get("gate_workfunction_eV", 5.15)),
            polarization_scale=float(spec.get("polarization_scale", 1.0)),
            surface_donor_conc=float(spec.get("surface_donor_conc", 5.0e13)),
            surface_donor_energy_eV=float(spec.get("surface_donor_energy_eV", 1.2)),
            mu_2deg=float(spec.get("mu_2deg", 1500.0)),
            T=float(spec.get("T", 300.0)),
            width_cm=float(spec.get("width_cm", 1.0)),
            nx_ohmic=int(spec.get("nx_ohmic", 5)),
            nx_sg=int(spec.get("nx_sg", 10)),
            nx_g=int(spec.get("nx_g", 16)),
            nx_gd=int(spec.get("nx_gd", 14)),
            ny_buf=int(spec.get("ny_buf", 10)),
            ny_ch=int(spec.get("ny_ch", 24)),
            ny_bar=int(spec.get("ny_bar", 10)),
            ny_pgan=int(spec.get("ny_pgan", 10)),
        )
    if device_type == "mos_capacitor":
        return build_mos_capacitor_2d(
            width_x_um=float(spec.get("width_x_um", 0.5)),
            H_si_um=float(spec.get("H_si_um", 1.0)),
            t_ox_nm=float(spec.get("t_ox_nm", 15.0)),
            Na_sub=float(spec.get("Na_sub", 1.0e17)),
            workfunction_shift=float(spec.get("workfunction_shift", 0.0)),
            width_cm=float(spec.get("width_cm", 1.0)),
            nx=int(spec.get("nx", 4)),
            ny_ox=int(spec.get("ny_ox", 4)),
            ny_si_surf=int(spec.get("ny_si_surf", 24)),
            ny_si_bulk=int(spec.get("ny_si_bulk", 12)),
        )
    raise ValueError(f"Unsupported device_type: {device_type!r}")


from simtcad.notes.hooks import completed_run as _notes_completed, deferred_run as _notes_deferred


@dataclass
class _ParallelNodeTask:
    runner: Any
    args: tuple[Any, ...]


def _run_parallel_node(task: _ParallelNodeTask) -> FlowNodeResult:
    return task.runner._execute_single(*task.args)


def _resolve_parallel_options(
    cfg: dict[str, Any],
    jobs: int | None,
    threads_per_worker: int | None,
) -> tuple[int, int]:
    from simtcad.parallel import positive_int

    options = cfg.get("parallel", {})
    if not isinstance(options, dict):
        raise ValueError("[parallel] must be a TOML table")
    unknown = set(options) - {"jobs", "threads_per_worker"}
    if unknown:
        raise ValueError(f"Unknown [parallel] option(s): {', '.join(sorted(unknown))}")
    n_jobs = jobs if jobs is not None else options.get("jobs", 1)
    n_threads = threads_per_worker if threads_per_worker is not None else options.get("threads_per_worker", 1)
    return positive_int(n_jobs, "jobs"), positive_int(n_threads, "threads_per_worker")


class FlowRunner:
    """Executes TOML or native .otd/.ots SimTCAD decks with parameter sweeps and saves results."""

    def __init__(self, output_root: str | Path = "results") -> None:
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)

    @_notes_completed
    def run_toml(
        self,
        deck_path: str | Path,
        extra_params: dict[str, Any] | None = None,
        jobs: int | None = None,
        threads_per_worker: int | None = None,
    ) -> FlowRunResult:
        deck_path = Path(deck_path)
        with deck_path.open("rb") as f:
            cfg = tomllib.load(f)

        proj_name = str(cfg.get("project", {}).get("name", deck_path.stem))
        device_cfg = dict(cfg.get("device", {}))
        device_type = str(device_cfg.pop("type", "pn_diode"))
        physics_cfg = dict(cfg.get("physics", {}))
        solve_cfg = dict(cfg.get("solve", {}))
        sweep_cfg = dict(cfg.get("sweep", {}))

        n_jobs, n_threads = _resolve_parallel_options(cfg, jobs, threads_per_worker)

        # Expand Cartesian product of sweep parameters
        if sweep_cfg:
            keys = list(sweep_cfg.keys())
            val_lists = [v if isinstance(v, list) else [v] for v in sweep_cfg.values()]
            combos = [dict(zip(keys, vals)) for vals in itertools.product(*val_lists)]
        else:
            combos = [{}]

        return self._run_combinations(
            proj_name, str(deck_path), device_type, device_cfg, physics_cfg, solve_cfg,
            combos, extra_params=extra_params, jobs=n_jobs, threads_per_worker=n_threads,
        )

    def run_curves(
        self,
        device_type: str,
        curves: list[dict[str, Any]],
        *,
        device: dict[str, Any] | None = None,
        physics: dict[str, Any] | None = None,
        solve: dict[str, Any] | None = None,
        jobs: int = 1,
        threads_per_worker: int = 1,
    ) -> FlowRunResult:
        """Run independent complete curves, each with its own parameter overrides."""
        n_jobs, n_threads = _resolve_parallel_options({}, jobs, threads_per_worker)
        return self._run_combinations(
            f"{device_type}_curves", "", device_type, dict(device or {}), dict(physics or {}),
            dict(solve or {}), [dict(c) for c in curves], extra_params=None,
            jobs=n_jobs, threads_per_worker=n_threads,
        )

    def _run_combinations(
        self,
        proj_name: str,
        deck_path: str,
        device_type: str,
        device_cfg: dict[str, Any],
        physics_cfg: dict[str, Any],
        solve_cfg: dict[str, Any],
        combos: list[dict[str, Any]],
        *,
        extra_params: dict[str, Any] | None,
        jobs: int,
        threads_per_worker: int,
    ) -> FlowRunResult:
        out_dir = self.output_root / proj_name
        out_dir.mkdir(parents=True, exist_ok=True)
        nodes: list[FlowNodeResult] = []
        tasks: list[tuple[Any, ...]] = []

        for idx, combo in enumerate(combos):
            merged_params = dict(combo)
            if extra_params:
                merged_params.update(extra_params)

            dev_p = dict(device_cfg)
            phys_p = dict(physics_cfg)
            sol_p = dict(solve_cfg)
            for k, v in merged_params.items():
                if k in ("mobility_model", "enable_srh", "enable_auger", "linear_solver", "T", "tau_n", "tau_p", "mu_n0", "mu_p0"):
                    phys_p[k] = v
                elif k in ("terminal", "start", "stop", "steps", "fixed_biases"):
                    sol_p[k] = v
                else:
                    dev_p[k] = v

            node_id = f"n{idx:03d}"
            if jobs == 1:
                node_res = self._execute_single(node_id, device_type, dev_p, phys_p, sol_p, merged_params, out_dir)
                nodes.append(node_res)
            else:
                tasks.append((node_id, device_type, dev_p, phys_p, sol_p, merged_params, out_dir))

        failures: list[dict[str, Any]] = []
        if jobs > 1:
            from simtcad.parallel import ParallelFailure, run_parallel

            results = run_parallel(
                _run_parallel_node,
                [_ParallelNodeTask(self, task) for task in tasks],
                jobs=jobs,
                threads_per_worker=threads_per_worker,
                return_errors=True,
            )
            for task, result in zip(tasks, results):
                if isinstance(result, ParallelFailure):
                    failures.append({
                        "node_id": task[0],
                        "params": task[5],
                        "error_type": result.error_type,
                        "error": result.message,
                        "traceback": result.traceback,
                    })
                    warnings.warn(
                        f"Parallel sweep node {task[0]} failed: {result.error_type}: {result.message}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                else:
                    nodes.append(result)

        manifest_path = out_dir / "manifest.json"
        manifest = {
            "project_name": proj_name,
            "deck_path": str(deck_path),
            "device_type": device_type,
            "nodes": [
                {
                    "node_id": n.node_id,
                    "params": n.params,
                    "bias_terminal": n.bias_terminal,
                    "metrics": n.metrics,
                    "converged": n.converged,
                    "elapsed_s": round(n.elapsed_s, 4),
                    "csv_path": n.csv_path,
                    "fields_path": n.fields_path,
                    "mesh_stats": n.mesh_stats,
                    "settings": n.settings,
                }
                for n in nodes
            ],
        }
        if failures:
            manifest["failures"] = failures
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return FlowRunResult(
            project_name=proj_name,
            deck_path=str(deck_path),
            output_dir=str(out_dir),
            nodes=nodes,
            manifest_path=str(manifest_path),
            failures=failures,
        )

    @_notes_completed
    def run_native(
        self,
        deck_path: str | Path,
        params: dict[str, Any] | None = None,
    ) -> FlowRunResult:
        """Execute a native SimTCAD .otd device deck (with optional linked .ots structure deck)."""
        deck_path = Path(deck_path)
        text = deck_path.read_text(encoding="utf-8")
        from simtcad.deck.parser import substitute_params
        from simtcad.device.breakdown_deck import extract_breakdown_steps
        stripped, breakdown_steps = extract_breakdown_steps(substitute_params(text, params))
        ddeck = parse_device_deck(stripped if breakdown_steps else text, params=params)

        proj_name = str(ddeck.workspace.get("name", deck_path.stem))
        device_type = str(ddeck.workspace.get("device_type", "pn_diode"))
        dev_p: dict[str, Any] = {}

        # Optional linked .ots structure deck
        if "structure" in ddeck.workspace:
            struct_path = (deck_path.parent / str(ddeck.workspace["structure"])).resolve()
            if struct_path.exists():
                sdeck = parse_structure_deck(struct_path.read_text(encoding="utf-8"), params=params)
                dev_p.update(self._structure_deck_to_params(device_type, sdeck))

        # Allow direct workspace overrides (e.g. Na, Nd, t_ox_nm, L_gate_um)
        for k, v in ddeck.workspace.items():
            if k not in ("name", "device_type", "structure", "output_dir"):
                dev_p[k] = v

        phys_p = dict(ddeck.models)
        # Extract Bias, Ramp, Transient, and AC from Sequence
        fixed_biases = {name: float(cfg.get("bias", 0.0)) for name, cfg in ddeck.terminals.items()}
        ramp_step = None
        transient_step = None
        ac_step = None
        for step in ddeck.sequence:
            if step["op"] == "Bias":
                t = str(step.get("terminal", ""))
                if t:
                    fixed_biases[t] = float(step.get("value", 0.0))
            elif step["op"] == "Ramp":
                ramp_step = step
            elif step["op"] == "Transient":
                transient_step = step
            elif step["op"] == "AC":
                ac_step = step

        sol_p: dict[str, Any] = {
            "fixed_biases": fixed_biases,
            "terminal_specs": ddeck.terminals,
            "traps": ddeck.traps,
        }
        if transient_step:
            sol_p["mode"] = "transient"
            sol_p["transient"] = transient_step
        elif ac_step:
            sol_p["mode"] = "ac"
            sol_p["ac"] = ac_step
        elif ramp_step:
            sol_p["mode"] = "dc_ramp"
            sol_p["terminal"] = str(ramp_step["terminal"])
            sol_p["start"] = float(ramp_step["start"])
            sol_p["stop"] = float(ramp_step["stop"])
            sol_p["steps"] = int(ramp_step["steps"])

        aval = str(phys_p.get("avalanche_model", "none")).lower()
        if breakdown_steps:
            spec = dict(breakdown_steps[-1])
            terminal = str(spec.get("terminal", "anode" if device_type == "pn_diode" else "drain"))
            if "stop" not in spec:
                raise ValueError("Breakdown requires stop voltage")
            sol_p.update({
                "mode": "breakdown",
                "terminal": terminal,
                "start": float(spec.get("start", 0.0)),
                "stop": float(spec["stop"]),
                "method": str(spec.get("method", "voltage")),
                "compliance": spec.get("compliance", 1.0e-4),
            })
            for k in ("resistance", "steps", "initial_step"):
                if k in spec:
                    sol_p[k] = spec[k]
        elif aval not in ("none", "off", ""):
            if sol_p.get("mode", "dc_ramp") != "dc_ramp":
                raise ValueError("avalanche_model supports only DC breakdown sweeps")
            sol_p["mode"] = "breakdown"

        out_dir = self.output_root / proj_name
        out_dir.mkdir(parents=True, exist_ok=True)
        node_res = self._execute_single("n000", device_type, dev_p, phys_p, sol_p, params or {}, out_dir)

        manifest_path = out_dir / "manifest.json"
        manifest = {
            "project_name": proj_name,
            "deck_path": str(deck_path),
            "device_type": device_type,
            "nodes": [
                {
                    "node_id": node_res.node_id,
                    "params": node_res.params,
                    "bias_terminal": node_res.bias_terminal,
                    "metrics": node_res.metrics,
                    "converged": node_res.converged,
                    "elapsed_s": round(node_res.elapsed_s, 4),
                    "csv_path": node_res.csv_path,
                    "fields_path": node_res.fields_path,
                    "mesh_stats": node_res.mesh_stats,
                    "settings": node_res.settings,
                }
            ],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return FlowRunResult(
            project_name=proj_name,
            deck_path=str(deck_path),
            output_dir=str(out_dir),
            nodes=[node_res],
            manifest_path=str(manifest_path),
        )

    @staticmethod
    def _structure_deck_to_params(device_type: str, sdeck: Any) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if getattr(sdeck, "dim", 2) == 3:
            params["dim"] = 3
        base_type = device_type[:-3] if device_type.endswith("_3d") else device_type
        if base_type == "pn_diode":
            for reg in sdeck.regions:
                if "box" in reg and len(reg["box"]) == 4:
                    x0, y0, x1, y1 = [float(v) for v in reg["box"]]
                    params["length_um"] = x1 - x0
                    params["height_um"] = y1 - y0
            for prof in sdeck.profiles:
                sp = str(prof.get("species", "")).lower()
                if sp == "acceptor":
                    params["Na"] = float(prof.get("conc", 1e16))
                    if "box" in prof and len(prof["box"]) == 4:
                        params["junction_um"] = float(prof["box"][2])
                elif sp == "donor":
                    params["Nd"] = float(prof.get("conc", 1e16))
            if "nx_half" in sdeck.mesh_spec:
                params["nx_half"] = int(sdeck.mesh_spec["nx_half"])
            if "ny" in sdeck.mesh_spec:
                params["ny"] = int(sdeck.mesh_spec["ny"])
        elif base_type == "mosfet":
            for reg in sdeck.regions:
                mat = str(reg.get("material", "")).lower()
                if mat == "sio2" and "thickness_nm" in reg:
                    params["t_ox_nm"] = float(reg["thickness_nm"])
                if "L_gate_um" in reg:
                    params["L_gate_um"] = float(reg["L_gate_um"])
                if "box" in reg and len(reg["box"]) == 6:
                    x0, y0, z0, x1, y1, z1 = [float(v) for v in reg["box"]]
                    params["H_si_um"] = y1 - y0
                    params["W_um"] = z1 - z0
                for k in ("W_um", "W_fox_side_um", "fox_recess_um", "gate_overhang_um", "L_sd_um"):
                    if k in reg:
                        params[k] = float(reg[k])
            for prof in sdeck.profiles:
                sp = str(prof.get("species", "")).lower()
                if sp == "acceptor":
                    params["Na_sub"] = float(prof.get("conc", 1e17))
                elif sp == "donor":
                    params["Nd_sd"] = float(prof.get("conc", 1e19))
                    if "depth" in prof:
                        params["xj_um"] = float(prof["depth"])
            for k in ("nx_sd", "nx_ch", "ny_si_surf", "ny_si_bulk", "ny_ox", "nz_active", "nz_fox"):
                if k in sdeck.mesh_spec:
                    params[k] = int(sdeck.mesh_spec[k])
        elif device_type in ("gan_hemt", "gan_hemt_dmode", "gan_hemt_pgate"):
            for reg in sdeck.regions:
                mat = str(reg.get("material", "")).lower()
                rname = str(reg.get("name", "")).lower()
                if "algan" in mat or (mat.startswith("al") and "gan" in mat):
                    if "thickness_nm" in reg:
                        params["t_bar_nm"] = float(reg["thickness_nm"])
                    if "al_fraction" in reg:
                        params["al_fraction"] = float(reg["al_fraction"])
                    else:
                        import re as _re
                        m_al = _re.match(r"al([0-9]*\.?[0-9]+)ga", mat)
                        if m_al:
                            params["al_fraction"] = float(m_al.group(1))
                elif mat == "aln" and "thickness_nm" in reg:
                    params["t_aln_nm"] = float(reg["thickness_nm"])
                elif ("pgan" in rname or "p-gan" in mat or "pgan" in mat) and "thickness_nm" in reg:
                    params["t_pgan_nm"] = float(reg["thickness_nm"])
                elif "cap" in rname and "thickness_nm" in reg:
                    params["t_cap_nm"] = float(reg["thickness_nm"])
                elif "channel" in rname and "thickness_nm" in reg:
                    params["H_ch_nm"] = float(reg["thickness_nm"])
                elif "buffer" in rname and "thickness_nm" in reg:
                    params["H_buf_nm"] = float(reg["thickness_nm"])
                for lk in ("L_g_um", "L_gate_um", "L_sg_um", "L_gd_um", "L_ohmic_um"):
                    if lk in reg:
                        params[lk] = float(reg[lk])
            for c in sdeck.contacts:
                if str(c.get("name", "")).lower() == "gate":
                    if "workfunction_eV" in c:
                        params["gate_workfunction_eV"] = float(c["workfunction_eV"])
                    if "barrier_height_eV" in c:
                        params["gate_barrier_eV"] = float(c["barrier_height_eV"])
                    if "kind" in c and device_type == "gan_hemt_pgate":
                        params["gate_kind"] = str(c["kind"])
            for prof in sdeck.profiles:
                sp = str(prof.get("species", "")).lower()
                pname = str(prof.get("name", "")).lower()
                if "mg" in sp or ("acceptor" in sp and "pgan" in pname):
                    params["Na_pgan"] = float(prof.get("conc", 1.5e19))
                elif "trap" in pname or "carbon" in sp or "fe" in sp:
                    params["N_trap_buf"] = float(prof.get("conc", 1.0e17))
                elif "donor" in sp and ("sd" in pname or "ohmic" in pname):
                    params["Nd_sd"] = float(prof.get("conc", 1.0e19))
                elif "donor" in sp and "ch" in pname:
                    params["Nd_ch"] = float(prof.get("conc", 1.0e15))
            for mk in ("nx_g", "nx_sg", "nx_gd", "ny_ch", "ny_bar", "ny_buf", "ny_pgan"):
                if mk in sdeck.mesh_spec:
                    params[mk] = int(sdeck.mesh_spec[mk])
        if base_type == "pn_diode":
            for reg in sdeck.regions:
                if "box" in reg and len(reg["box"]) == 6:
                    x0, y0, z0, x1, y1, z1 = [float(v) for v in reg["box"]]
                    params["length_um"] = x1 - x0
                    params["height_um"] = y1 - y0
                    params["width_um"] = z1 - z0
            if "nz" in sdeck.mesh_spec:
                params["nz"] = int(sdeck.mesh_spec["nz"])
        for ref in getattr(sdeck, "refinements", []):
            sp = float(ref.get("spacing", 0.0))
            if sp > 0.0:
                for axis_key, param_key in (("x", "x_refinements"), ("y", "y_refinements"), ("z", "z_refinements")):
                    if axis_key in ref and len(ref[axis_key]) == 2:
                        a, b = float(ref[axis_key][0]), float(ref[axis_key][1])
                        params.setdefault(param_key, []).append((a, b, sp))
        return params

    def _execute_single(
        self,
        node_id: str,
        device_type: str,
        dev_p: dict[str, Any],
        phys_p: dict[str, Any],
        sol_p: dict[str, Any],
        params_record: dict[str, Any],
        out_dir: Path,
    ) -> FlowNodeResult:
        if int(dev_p.get("dim", 2)) == 3 or device_type in ("mosfet_3d", "pn_diode_3d"):
            if sol_p.get("mode") == "breakdown" or str(phys_p.get("avalanche_model", "none")).lower() not in ("none", "off", ""):
                raise ValueError("impact ionization is implemented only for 2D devices")
            return self._execute_single_3d(node_id, device_type, dev_p, phys_p, sol_p, params_record, out_dir)
        t0 = time.perf_counter()
        mesh = _build_mesh_from_spec(device_type, dev_p)
        if (sol_p.get("mode") == "breakdown" and device_type == "pn_diode"
                and str(dev_p.get("profile", "")).lower() in ("abrupt_p+n", "abrupt")):
            from simtcad.device.breakdown_deck import _mesh_for
            mesh = _mesh_for(device_type, dev_p)
        mat = MaterialParams(
            T=float(phys_p.get("T", 300.0)),
            mu_n0=float(phys_p.get("mu_n0", 1000.0)),
            mu_p0=float(phys_p.get("mu_p0", 400.0)),
            tau_n=float(phys_p.get("tau_n", 1e-7)),
            tau_p=float(phys_p.get("tau_p", 1e-7)),
        )
        default_mob = "gan_2deg" if device_type.startswith("gan_hemt") else "caughey_thomas"
        pol_ov = float(phys_p["polarization_scale"]) if "polarization_scale" in phys_p else None
        cfg = SolverConfig(
            mobility_model=str(phys_p.get("mobility_model", default_mob)),
            enable_srh=bool(phys_p.get("enable_srh", True)),
            enable_auger=bool(phys_p.get("enable_auger", False)),
            bgn_model=str(phys_p.get("bgn_model", "none")),
            srh_lifetime_model=str(phys_p.get("srh_lifetime_model", "constant")),
            srh_temp_dependence=bool(phys_p.get("srh_temp_dependence", False)),
            masetti_donor=str(phys_p.get("masetti_donor", "As")),
            enable_incomplete_ionization=bool(phys_p.get("enable_incomplete_ionization", True)),
            enable_traps=bool(phys_p.get("enable_traps", True)),
            polarization_scale=pol_ov,
            linear_solver=str(phys_p.get("linear_solver", "superlu")),
            statistics=str(phys_p.get("statistics", "boltzmann")),
        )
        solver = DeviceSolver2D(mesh, mat, cfg)
        eq_state = solver.solve_equilibrium()
        from simtcad.device.tunneling_deck import apply_deck_tunneling
        apply_deck_tunneling(solver, phys_p)  # band2band / tat keys in Models

        fixed = {k: float(v) for k, v in sol_p.get("fixed_biases", {}).items()}
        # Build optional TrapSpec list from Traps block
        # No explicit Traps block -> None, so transient/AC inherit the mesh bulk traps (e.g. GaN buffer traps)
        trap_specs: list[TrapSpec] | None = [] if sol_p.get("traps") else None
        for tname, tcfg in (sol_p.get("traps") or {}).items():
            trap_specs.append(
                TrapSpec(
                    name=str(tname),
                    kind=str(tcfg.get("kind", "acceptor")),
                    conc=float(tcfg.get("conc", 1.0e15)),
                    energy_eV=float(tcfg.get("energy_eV", 0.56)),
                    ref=str(tcfg.get("ref", "Ec")),
                    sigma_n=float(tcfg.get("sigma_n", 1.0e-15)),
                    sigma_p=float(tcfg.get("sigma_p", 1.0e-15)),
                )
            )

        mode = str(sol_p.get("mode", "dc_ramp"))
        if mode == "breakdown":
            return self._execute_breakdown(
                node_id, device_type, dev_p, phys_p, sol_p, params_record, out_dir,
                mesh, solver, fixed, t0,
            )
        if mode == "transient":
            return self._execute_transient(
                node_id, device_type, dev_p, phys_p, sol_p, params_record, out_dir,
                mesh, cfg, solver, fixed, trap_specs, t0,
            )
        if mode == "ac":
            return self._execute_ac(
                node_id, device_type, dev_p, phys_p, sol_p, params_record, out_dir,
                mesh, cfg, solver, fixed, trap_specs, t0,
            )

        seq_ramps = list(sol_p.get("ramps") or [])
        seq_records: list[dict[str, Any]] = []
        seq_last: list[Any] = []
        if seq_ramps:
            # Sequential multi-electrode ramps: execute every ramp in order and record each segment.
            swept_terms = {str(rp["terminal"]) for rp in seq_ramps}
            for term_name, target_v in fixed.items():
                if term_name not in swept_terms and abs(target_v) > 1e-9:
                    n_pre = max(2, int(abs(target_v) / 0.1) + 1)
                    solver.sweep_bias(term_name, np.linspace(0.0, target_v, n_pre)[1:])
            held = {k: v for k, v in fixed.items() if k not in swept_terms}
            cur = {name: 0.0 for name in mesh.contacts}
            for i_seg, rp in enumerate(seq_ramps):
                tname = str(rp["terminal"])
                vals = np.linspace(float(rp["start"]), float(rp["stop"]), int(rp.get("steps", 11)))
                fb = dict(held)
                for k, v in cur.items():
                    if k != tname and k not in fb:
                        fb[k] = v
                seg = solver.sweep_bias(tname, vals, fixed_biases=fb)
                seq_last = list(seg)
                for v, rr in zip(vals, seg):
                    seq_records.append({"segment": i_seg, "terminal": tname, "value": float(v),
                                        "biases": dict(rr.biases), "currents": dict(rr.currents),
                                        "converged": bool(rr.converged)})
                cur[tname] = float(vals[-1])
        else:
            # Ramp fixed nonzero biases smoothly from 0 before main sweep
            for term_name, target_v in fixed.items():
                if abs(target_v) > 1e-9:
                    step_size = 0.5 if abs(target_v) > 1.0 else 0.1
                    n_pre = max(2, int(abs(target_v) / step_size) + 1)
                    solver.sweep_bias(term_name, np.linspace(0.0, target_v, n_pre)[1:])

        terminal = str(sol_p.get("terminal", "anode" if device_type == "pn_diode" else "gate"))
        start = float(sol_p.get("start", 0.0))
        stop = float(sol_p.get("stop", 0.7 if device_type == "pn_diode" else 2.0))
        steps = int(sol_p.get("steps", 15))
        values = np.linspace(start, stop, steps)

        last_rp = seq_ramps[-1] if seq_ramps else None
        if (last_rp is not None and len(seq_last) == len(values)
                and str(last_rp["terminal"]) == terminal
                and np.allclose(np.linspace(float(last_rp["start"]), float(last_rp["stop"]),
                                            int(last_rp.get("steps", 11))), values)):
            # The final sequential ramp is exactly the reported sweep: reuse it instead of
            # re-sweeping from `start`, which would jump back from the end bias.
            results = seq_last
        else:
            if seq_ramps:
                # Continue from the bias reached by the sequential ramps to the sweep start.
                cur_v = float(cur.get(terminal, 0.0))
                if abs(cur_v - start) > 1e-12:
                    fb_pre = dict(fixed)
                    for k, v in cur.items():
                        if k != terminal and k not in fb_pre:
                            fb_pre[k] = v
                    n_pre = max(2, int(abs(cur_v - start) / 0.1) + 1)
                    solver.sweep_bias(terminal, np.linspace(cur_v, start, n_pre)[1:], fixed_biases=fb_pre)
            results = solver.sweep_bias(terminal, values, fixed_biases=fixed)
        elapsed = time.perf_counter() - t0
        converged = all(r.converged for r in results)
        if seq_records:
            converged = converged and all(r["converged"] for r in seq_records)

        term_names = list(mesh.contacts.keys())
        currents: dict[str, list[float]] = {t: [r.currents[t] for r in results] for t in term_names}

        metrics: dict[str, float] = {}
        if device_type == "pn_diode":
            ia = np.abs(np.array(currents["anode"]))
            n_id, i0 = extract_diode_ideality(values, ia, mat=mat)
            metrics["ideality_factor"] = n_id
            metrics["I0_A_per_cm"] = i0
            metrics["I_max_A_per_cm"] = float(np.max(ia))
        elif device_type == "mosfet" and terminal == "gate":
            vd = float(fixed.get("drain", 0.05))
            id_arr = np.abs(np.array(currents["drain"]))
            m = extract_mosfet_metrics(
                values,
                id_arr,
                vd,
                W_cm=mesh.width,
                L_cm=float(dev_p.get("L_gate_um", 1.0)) * 1e-4,
            )
            metrics["vth_extrap_V"] = m.vth_extrap
            metrics["vth_cc_V"] = m.vth_const_curr
            metrics["ss_mV_dec"] = m.ss_mv_dec
            metrics["i_on_A_per_cm"] = m.i_on
            metrics["i_off_A_per_cm"] = m.i_off
            metrics["ion_ioff_ratio"] = m.ion_ioff_ratio
        elif device_type.startswith("gan_hemt") and terminal == "gate":
            vd = float(fixed.get("drain", 0.1))
            id_arr = np.abs(np.array(currents["drain"]))
            hm = extract_hemt_metrics(values, id_arr, vd, W_cm=mesh.width)
            metrics["vth_max_gm_V"] = hm.vth_max_gm
            metrics["vth_1mA_mm_V"] = hm.vth_const_curr
            metrics["gm_max_mS_mm"] = hm.gm_max_ms_mm
            metrics["id_max_A_mm"] = hm.id_max_a_mm
            metrics["ss_mV_dec"] = hm.ss_mv_dec
            metrics["ion_ioff_ratio"] = hm.ion_ioff_ratio
            metrics["ns_eq_cm2"] = eq_state.sheet_electron_density()

        gate_leak = None
        from simtcad.device.tunneling_deck import gate_requested, gate_tunneling_current
        if gate_requested(phys_p) and results and "gate" in mesh.contacts:
            gate_leak = [gate_tunneling_current(mesh, rr.psi) for rr in results]
            currents["gate_tunnel"] = [float(g["I_gate_A_per_cm"]) for g in gate_leak]
            term_names = term_names + ["gate_tunnel"]
            metrics["I_gate_tunnel_max_A_per_cm"] = float(max(abs(c) for c in currents["gate_tunnel"]))

        csv_path = out_dir / f"{node_id}_iv.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([f"V_{terminal}"] + [f"I_{t}" for t in term_names])
            for k, v in enumerate(values):
                writer.writerow([f"{v:.6g}"] + [f"{currents[t][k]:.8e}" for t in term_names])
        if seq_records:
            seq_path = out_dir / f"{node_id}_sequential_iv.csv"
            with seq_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["segment", "ramp_terminal", "V_ramp"] + [f"V_{t}" for t in term_names]
                                + [f"I_{t}" for t in term_names])
                for rec in seq_records:
                    writer.writerow([rec["segment"], rec["terminal"], f"{rec['value']:.6g}"]
                                    + [f"{float(rec['biases'].get(t, 0.0)):.6g}" for t in term_names]
                                    + [f"{float(rec['currents'].get(t, 0.0)):.8e}" for t in term_names])
            metrics["sequential_ramps"] = float(len(seq_ramps))
            metrics["sequential_points"] = float(len(seq_records))
            metrics["sequential_converged"] = 1.0 if all(r["converged"] for r in seq_records) else 0.0

        fields_path = out_dir / f"{node_id}_fields.npz"
        mesh_stats = {
            "nodes": int(mesh.n_nodes), "nx": int(mesh.nx), "ny": int(mesh.ny),
            "cells": int(mesh.cell_region.size), "degrees_of_freedom": int(solver.n_dof),
            "min_dx_nm": float(np.min(np.diff(mesh.x)) * 1e7),
            "max_dx_nm": float(np.max(np.diff(mesh.x)) * 1e7),
            "min_dy_nm": float(np.min(np.diff(mesh.y)) * 1e7),
            "max_dy_nm": float(np.max(np.diff(mesh.y)) * 1e7),
        }
        if results:
            last = results[-1]
            save_kw: dict[str, Any] = dict(
                x=mesh.x, y=mesh.y, psi=last.psi, n=last.n, p=last.p,
                net_doping=mesh.net_doping, cell_region=mesh.cell_region,
                silicon=mesh.node_is_silicon().reshape(mesh.ny, mesh.nx),
            )
            if last.Ec is not None and last.Ev is not None:
                save_kw["Ec"] = last.Ec
                save_kw["Ev"] = last.Ev
            if eq_state.Ec is not None and eq_state.Ev is not None:
                save_kw["Ec_eq"] = eq_state.Ec
                save_kw["Ev_eq"] = eq_state.Ev
                save_kw["n_eq"] = eq_state.n
                save_kw["p_eq"] = eq_state.p
            if device_type.startswith("gan_hemt"):
                save_kw["sweep_bias"] = np.asarray(values, dtype=np.float64)
                save_kw["ns_vs_bias"] = np.array([r.sheet_electron_density() for r in results], dtype=np.float64)
            np.savez_compressed(fields_path, **save_kw)
        settings = {
            "device": dev_p, "physics": phys_p, "solve": sol_p,
            "width_cm": float(mesh.width),
            "linear_solver": cfg.linear_solver,
            "final_bias": {k: float(v) for k, v in results[-1].biases.items()} if results else {},
        }
        return FlowNodeResult(
            node_id=node_id,
            params=params_record,
            device_type=device_type,
            bias_terminal=terminal,
            bias_values=[float(v) for v in values],
            currents=currents,
            metrics=metrics,
            converged=converged,
            elapsed_s=elapsed,
            csv_path=str(csv_path),
            last_state=results[-1] if results else None,
            fields_path=str(fields_path) if results else "",
            mesh_stats=mesh_stats,
            settings=settings,
        )


    def _execute_single_3d(
        self,
        node_id: str,
        device_type: str,
        dev_p: dict[str, Any],
        phys_p: dict[str, Any],
        sol_p: dict[str, Any],
        params_record: dict[str, Any],
        out_dir: Path,
    ) -> FlowNodeResult:
        from simtcad.device.solver3d import DeviceSolver3D, SolverConfig3D
        from simtcad.geom.mesh3d import build_mosfet_3d, build_pn_diode_3d

        t0 = time.perf_counter()
        base_type = device_type[:-3] if device_type.endswith("_3d") else device_type
        if base_type == "pn_diode":
            mesh = build_pn_diode_3d(
                length_um=float(dev_p.get("length_um", 2.0)),
                height_um=float(dev_p.get("height_um", 0.5)),
                width_um=float(dev_p.get("width_um", 1.0)),
                junction_um=float(dev_p.get("junction_um", 1.0)),
                Na=float(dev_p.get("Na", 1.0e16)),
                Nd=float(dev_p.get("Nd", 1.0e16)),
                nx_half=int(dev_p.get("nx_half", 20)),
                ny=int(dev_p.get("ny", 4)),
                nz=int(dev_p.get("nz", 4)),
                x_refinements=dev_p.get("x_refinements"),
                y_refinements=dev_p.get("y_refinements"),
                z_refinements=dev_p.get("z_refinements"),
            )
            w_eff_cm = mesh.width_z
        elif base_type == "mosfet":
            w_um = float(dev_p.get("W_um", 1.0))
            mesh = build_mosfet_3d(
                L_gate_um=float(dev_p.get("L_gate_um", 1.0)),
                L_sd_um=float(dev_p.get("L_sd_um", 0.5)),
                H_si_um=float(dev_p.get("H_si_um", 0.8)),
                W_um=w_um,
                t_ox_nm=float(dev_p.get("t_ox_nm", 15.0)),
                xj_um=float(dev_p.get("xj_um", 0.15)),
                Na_sub=float(dev_p.get("Na_sub", 1.0e17)),
                Nd_sd=float(dev_p.get("Nd_sd", 1.0e19)),
                workfunction_shift=float(dev_p.get("workfunction_shift", 0.0)),
                nx_sd=int(dev_p.get("nx_sd", 6)),
                nx_ch=int(dev_p.get("nx_ch", 12)),
                ny_si_surf=int(dev_p.get("ny_si_surf", 10)),
                ny_si_bulk=int(dev_p.get("ny_si_bulk", 5)),
                ny_ox=int(dev_p.get("ny_ox", 3)),
                nz_active=int(dev_p.get("nz_active", 5)),
                W_fox_side_um=float(dev_p.get("W_fox_side_um", 0.0)),
                fox_recess_um=float(dev_p.get("fox_recess_um", 0.0)),
                gate_overhang_um=float(dev_p.get("gate_overhang_um", 0.0)),
                nz_fox=int(dev_p.get("nz_fox", 3)),
                doping_profile=str(dev_p.get("doping_profile", "box")),
                x_refinements=dev_p.get("x_refinements"),
                y_refinements=dev_p.get("y_refinements"),
                z_refinements=dev_p.get("z_refinements"),
            )
            w_eff_cm = w_um * 1e-4
        else:
            raise ValueError(f"Unsupported 3D device_type: {device_type!r}")

        mat = MaterialParams(
            T=float(phys_p.get("T", 300.0)),
            mu_n0=float(phys_p.get("mu_n0", 1000.0)),
            mu_p0=float(phys_p.get("mu_p0", 400.0)),
            tau_n=float(phys_p.get("tau_n", 1e-7)),
            tau_p=float(phys_p.get("tau_p", 1e-7)),
        )
        cfg = SolverConfig3D(
            mobility_model=str(phys_p.get("mobility_model", "caughey_thomas")),
            enable_srh=bool(phys_p.get("enable_srh", True)),
            enable_auger=bool(phys_p.get("enable_auger", False)),
            linear_solver=str(phys_p.get("linear_solver", "auto")),
            statistics=str(phys_p.get("statistics", "boltzmann")),
        )
        solver = DeviceSolver3D(mesh, mat, cfg)
        solver.solve_equilibrium()

        fixed = {k: float(v) for k, v in sol_p.get("fixed_biases", {}).items()}
        seq_ramps = list(sol_p.get("ramps") or [])
        seq_records: list[dict[str, Any]] = []
        seq_last: list[Any] = []
        if seq_ramps:
            swept_terms = {str(rp["terminal"]) for rp in seq_ramps}
            held = {k: v for k, v in fixed.items() if k not in swept_terms}
            cur = {name: 0.0 for name in mesh.contacts}
            for i_seg, rp in enumerate(seq_ramps):
                tname = str(rp["terminal"])
                vals = np.linspace(float(rp["start"]), float(rp["stop"]), int(rp.get("steps", 11)))
                fb = dict(held)
                for k, v in cur.items():
                    if k != tname and k not in fb:
                        fb[k] = v
                seg = solver.sweep_bias(tname, vals, fixed_biases=fb)
                seq_last = list(seg)
                for v, rr in zip(vals, seg):
                    seq_records.append({"segment": i_seg, "terminal": tname, "value": float(v),
                                        "biases": dict(rr.biases), "currents": dict(rr.currents),
                                        "converged": bool(rr.converged)})
                cur[tname] = float(vals[-1])
        else:
            for term_name, target_v in fixed.items():
                if abs(target_v) > 1e-9:
                    n_pre = max(2, int(abs(target_v) / 0.1) + 1)
                    for v_step in np.linspace(0.0, target_v, n_pre)[1:]:
                        solver.solve_bias({term_name: float(v_step)})

        terminal = str(sol_p.get("terminal", "anode" if base_type == "pn_diode" else "gate"))
        start = float(sol_p.get("start", 0.0))
        stop = float(sol_p.get("stop", 0.7 if base_type == "pn_diode" else 2.0))
        steps = int(sol_p.get("steps", 11))
        values = np.linspace(start, stop, steps)

        last_rp = seq_ramps[-1] if seq_ramps else None
        if (last_rp is not None and len(seq_last) == len(values)
                and str(last_rp["terminal"]) == terminal
                and np.allclose(np.linspace(float(last_rp["start"]), float(last_rp["stop"]),
                                            int(last_rp.get("steps", 11))), values)):
            # The final sequential ramp is exactly the reported sweep: reuse it instead of
            # re-sweeping from `start`, which would jump back from the end bias.
            results = seq_last
        else:
            if seq_ramps:
                # Continue from the bias reached by the sequential ramps to the sweep start.
                cur_v = float(cur.get(terminal, 0.0))
                if abs(cur_v - start) > 1e-12:
                    fb_pre = dict(fixed)
                    for k, v in cur.items():
                        if k != terminal and k not in fb_pre:
                            fb_pre[k] = v
                    n_pre = max(2, int(abs(cur_v - start) / 0.1) + 1)
                    solver.sweep_bias(terminal, np.linspace(cur_v, start, n_pre)[1:], fixed_biases=fb_pre)
            results = solver.sweep_bias(terminal, values, fixed_biases=fixed)
        elapsed = time.perf_counter() - t0
        converged = all(r.converged for r in results)
        if seq_records:
            converged = converged and all(r["converged"] for r in seq_records)

        term_names = list(mesh.contacts.keys())
        currents: dict[str, list[float]] = {t: [r.currents[t] for r in results] for t in term_names}

        metrics: dict[str, float] = {}
        if base_type == "pn_diode":
            ia = np.abs(np.array(currents["anode"])) / max(w_eff_cm, 1e-12)
            n_id, i0 = extract_diode_ideality(values, ia, mat=mat)
            metrics["ideality_factor"] = n_id
            metrics["I0_A_per_cm"] = i0
            metrics["I_max_A"] = float(np.max(np.abs(currents["anode"])))
        elif base_type == "mosfet" and terminal == "gate":
            vd = float(fixed.get("drain", 0.05))
            id_arr = np.abs(np.array(currents["drain"]))
            m = extract_mosfet_metrics(
                values,
                id_arr,
                vd,
                W_cm=w_eff_cm,
                L_cm=float(dev_p.get("L_gate_um", 1.0)) * 1e-4,
            )
            metrics["vth_extrap_V"] = m.vth_extrap
            metrics["vth_cc_V"] = m.vth_const_curr
            metrics["ss_mV_dec"] = m.ss_mv_dec
            metrics["i_on_A_per_cm"] = m.i_on
            metrics["i_off_A_per_cm"] = m.i_off
            metrics["ion_ioff_ratio"] = m.ion_ioff_ratio

        csv_path = out_dir / f"{node_id}_iv.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([f"V_{terminal}"] + [f"I_{t}" for t in term_names])
            for k, v in enumerate(values):
                writer.writerow([f"{v:.6g}"] + [f"{currents[t][k]:.8e}" for t in term_names])
        if seq_records:
            seq_path = out_dir / f"{node_id}_sequential_iv.csv"
            with seq_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["segment", "ramp_terminal", "V_ramp"] + [f"V_{t}" for t in term_names]
                                + [f"I_{t}" for t in term_names])
                for rec in seq_records:
                    writer.writerow([rec["segment"], rec["terminal"], f"{rec['value']:.6g}"]
                                    + [f"{float(rec['biases'].get(t, 0.0)):.6g}" for t in term_names]
                                    + [f"{float(rec['currents'].get(t, 0.0)):.8e}" for t in term_names])
            metrics["sequential_ramps"] = float(len(seq_ramps))
            metrics["sequential_points"] = float(len(seq_records))
            metrics["sequential_converged"] = 1.0 if all(r["converged"] for r in seq_records) else 0.0

        fields_path = out_dir / f"{node_id}_fields_3d.npz"
        mesh_stats = {
            "dim": 3,
            "nodes": int(mesh.n_nodes),
            "nx": int(mesh.nx),
            "ny": int(mesh.ny),
            "nz": int(mesh.nz),
            "cells": int(mesh.n_cells),
            "degrees_of_freedom": int(solver.n_dof),
            "min_dx_nm": float(np.min(np.diff(mesh.x)) * 1e7),
            "min_dy_nm": float(np.min(np.diff(mesh.y)) * 1e7),
            "min_dz_nm": float(np.min(np.diff(mesh.z)) * 1e7),
        }
        if results:
            last = results[-1]
            np.savez_compressed(
                fields_path,
                x=mesh.x,
                y=mesh.y,
                z=mesh.z,
                psi=last.psi,
                n=last.n,
                p=last.p,
                net_doping=mesh.net_doping,
                cell_region=mesh.cell_region,
                silicon=mesh.node_is_silicon().reshape(mesh.nz, mesh.ny, mesh.nx),
            )
        settings = {
            "dim": 3,
            "device": dev_p,
            "physics": phys_p,
            "solve": sol_p,
            "width_cm": float(w_eff_cm),
            "linear_solver": solver.linear_backend,
            "final_bias": {k: float(v) for k, v in results[-1].biases.items()} if results else {},
        }
        return FlowNodeResult(
            node_id=node_id,
            params=params_record,
            device_type=device_type,
            bias_terminal=terminal,
            bias_values=[float(v) for v in values],
            currents=currents,
            metrics=metrics,
            converged=converged,
            elapsed_s=elapsed,
            csv_path=str(csv_path),
            last_state=results[-1] if results else None,  # type: ignore[arg-type]
            fields_path=str(fields_path) if results else "",
            mesh_stats=mesh_stats,
            settings=settings,
        )


    @staticmethod
    def _build_waveform(term_cfg: dict[str, Any], default_bias: float) -> Any:
        wf = str(term_cfg.get("waveform", "constant")).lower()
        if wf == "ramp":
            return RampWaveform(
                v_start=float(term_cfg.get("v_start", default_bias)),
                v_end=float(term_cfg.get("v_end", default_bias)),
                t_start=float(term_cfg.get("t_start", 0.0)),
                t_end=float(term_cfg.get("t_end", 1.0e-9)),
            )
        if wf == "pulse":
            return PulseWaveform(
                v_low=float(term_cfg.get("v_low", default_bias)),
                v_high=float(term_cfg.get("v_high", 1.0)),
                t_delay=float(term_cfg.get("t_delay", 0.0)),
                t_rise=float(term_cfg.get("t_rise", 1.0e-10)),
                t_width=float(term_cfg.get("t_width", 1.0e-8)),
                t_fall=float(term_cfg.get("t_fall", 1.0e-10)),
                period=float(term_cfg["period"]) if "period" in term_cfg else None,
            )
        if wf == "pwl":
            times = term_cfg.get("times", [0.0])
            volts = term_cfg.get("voltages", [default_bias])
            return PiecewiseLinearWaveform(tuple(zip(times, volts)))
        return ConstantWaveform(default_bias)

    def _execute_breakdown(
        self,
        node_id: str,
        device_type: str,
        dev_p: dict[str, Any],
        phys_p: dict[str, Any],
        sol_p: dict[str, Any],
        params_record: dict[str, Any],
        out_dir: Path,
        mesh: Mesh2D,
        solver: DeviceSolver2D,
        fixed: dict[str, float],
        t0: float,
    ) -> FlowNodeResult:
        from simtcad.device.breakdown import (
            breakdown_curve, breakdown_sweep, ionization_integral_bv, resistor_sweep,
        )
        from simtcad.device.impact import ImpactIonizationModel
        from simtcad.device.impact_solver import resolve_impact_material, solver_impact_material

        terminal = str(sol_p.get("terminal", "anode" if device_type == "pn_diode" else "drain"))
        start = float(sol_p.get("start", 0.0))
        stop = float(sol_p.get("stop", 0.0))
        fixed = dict(fixed)
        fixed.pop(terminal, None)
        for name, target in fixed.items():
            if abs(target) > 1e-9:
                step_size = 0.5 if abs(target) > 1.0 else 0.1
                n_pre = max(2, int(abs(target) / step_size) + 1)
                pre = solver.sweep_bias(name, np.linspace(0.0, target, n_pre)[1:])
                if not all(r.converged for r in pre):
                    raise RuntimeError(f"fixed bias ramp on {name} did not converge")

        solver.config.max_newton_iter = max(solver.config.max_newton_iter, 80)
        material = resolve_impact_material(solver, str(phys_p.get("avalanche_material", solver_impact_material(solver))))
        aval = str(phys_p.get("avalanche_model", "van_overstraeten"))
        drive = str(phys_p.get("avalanche_driving_force", "grad_quasi_fermi"))
        if drive not in ("grad_quasi_fermi", "electric_field"):
            raise ValueError(f"unknown avalanche driving force: {drive}")
        model = None if aval.lower() in ("none", "off") else ImpactIonizationModel(
            name=aval, material=material, T=solver.mat.T, driving_force=drive)
        comp = sol_p.get("compliance", 1.0e-4)
        compliance = None if comp is None or str(comp).lower() == "none" else float(comp)
        method = str(sol_p.get("method", "voltage")).lower()
        metrics: dict[str, float] = {}
        currents: dict[str, list[float]]

        if method == "ionization_integral":
            im = model or ImpactIonizationModel(material=material, T=solver.mat.T)
            ii = ionization_integral_bv(solver, terminal, stop, fixed_biases=fixed, model=im, start=start)
            sign = 1.0 if stop >= start else -1.0
            voltage = [sign * float(v) for v in ii["voltage"]]
            second_header = "ionization_integral"
            second = [float(v) for v in ii["integral"]]
            currents = {}
            converged = True
            stopped = "ionization_integral" if ii["bv"] is not None else "target"
            criterion = "ionization integral = 1" if ii["bv"] is not None else "breakdown not reached"
            bv = ii["bv"]
        else:
            if method == "voltage":
                kw = {}
                if "initial_step" in sol_p:
                    kw["initial_step"] = float(sol_p["initial_step"])
                elif device_type == "mosfet" or device_type.startswith("gan_hemt"):
                    kw["initial_step"] = 1.0
                r = breakdown_sweep(
                    solver, terminal, stop, fixed_biases=fixed, start=start,
                    compliance=compliance, model=model, material=material,
                    record_ionization=bool(sol_p.get("record_ionization", False)), **kw)
            elif method == "resistor":
                r = resistor_sweep(
                    solver, terminal, stop, float(sol_p.get("resistance", 1.0e6)),
                    fixed_biases=fixed, steps=int(sol_p.get("steps", 60)),
                    model=model, material=material, compliance=compliance)
            elif method in ("curve", "post_breakdown", "arclength", "arc_length"):
                r = breakdown_curve(solver, terminal, stop, fixed_biases=fixed,
                                    compliance=compliance, model=model, material=material)
            else:
                raise ValueError(f"unknown breakdown method: {method}")
            err = getattr(solver, "_impact_error", None)
            if err:
                raise RuntimeError(f"impact ionization assembly failed: {err}")
            voltage = [float(v) for v in r.voltage]
            second_header = f"abs_I_{terminal}"
            second = [float(v) for v in r.current]
            # Use the convention that positive current enters the reverse-biased
            # drain; this keeps the sign consistent with the sweep direction.
            sign = 1.0 if stop >= start else -1.0
            currents = {terminal: [sign * v for v in second]}
            stopped = r.stopped_by
            criterion = r.bv_criterion
            converged = (
                bool(voltage) and all(r.converged)
                and (stopped in ("compliance", "target", "post-breakdown branch traced")
                     or (stopped == "stall" and criterion.startswith("knee voltage")))
            )
            bv = r.bv if stopped != "target" else None
            if r.ionization:
                metrics["ionization_integral_max"] = float(max(r.ionization))

        if bv is not None:
            metrics["bv_V"] = float(bv)
        csv_path = out_dir / f"{node_id}_bv.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([f"V_{terminal}", second_header])
            for v, i in zip(voltage, second):
                writer.writerow([f"{v:.8g}", f"{i:.8e}"])
        fields_path = out_dir / f"{node_id}_fields.npz"
        np.savez_compressed(
            fields_path, x=mesh.x, y=mesh.y,
            psi=solver.psi.reshape(mesh.ny, mesh.nx),
            n=solver.n.reshape(mesh.ny, mesh.nx),
            p=solver.p.reshape(mesh.ny, mesh.nx),
            net_doping=mesh.net_doping, cell_region=mesh.cell_region,
        )
        return FlowNodeResult(
            node_id=node_id, params=params_record, device_type=device_type,
            bias_terminal=terminal, bias_values=voltage, currents=currents,
            metrics=metrics, converged=converged, elapsed_s=time.perf_counter() - t0,
            csv_path=str(csv_path), fields_path=str(fields_path),
            mesh_stats={"nodes": int(mesh.n_nodes), "nx": int(mesh.nx), "ny": int(mesh.ny)},
            settings={
                "device": dev_p, "physics": phys_p, "solve": sol_p, "mode": "breakdown",
                "avalanche_material": material,
                "avalanche_model": model.label if model is not None else "none",
                "driving_force": drive, "stopped_by": stopped, "bv_criterion": criterion,
            },
        )

    def _execute_transient(
        self,
        node_id: str,
        device_type: str,
        dev_p: dict[str, Any],
        phys_p: dict[str, Any],
        sol_p: dict[str, Any],
        params_record: dict[str, Any],
        out_dir: Path,
        mesh: Mesh2D,
        cfg: SolverConfig,
        solver: DeviceSolver2D,
        fixed: dict[str, float],
        trap_specs: list[TrapSpec] | None,
        t0: float,
    ) -> FlowNodeResult:
        tr_step = dict(sol_p.get("transient", {}))
        term_specs = sol_p.get("terminal_specs") or {}
        schedule: dict[str, Any] = {}
        for name in mesh.contacts:
            tcfg = term_specs.get(name, {})
            schedule[name] = self._build_waveform(tcfg, fixed.get(name, 0.0))

        t_cfg = TransientConfig(
            method=str(tr_step.get("method", "tr_bdf2")),
            t_start=float(tr_step.get("t_start", tr_step.get("InitialTime", 0.0))),
            t_end=float(tr_step.get("t_end", tr_step.get("FinalTime", 1.0e-6))),
            dt_init=float(tr_step.get("dt_init", tr_step.get("InitialStep", 1.0e-12))),
            dt_max=float(tr_step.get("dt_max", tr_step.get("MaxStep", 1.0e-8))),
            rtol=float(tr_step.get("rtol", 1.0e-3)),
        )
        ts = TransientSolver2D(solver, traps=trap_specs, config=t_cfg)
        tr_res = ts.run(schedule, initialize_dc=True)
        elapsed = time.perf_counter() - t0

        term_names = list(mesh.contacts.keys())
        csv_path = out_dir / f"{node_id}_transient.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["time_s"]
                + [f"V_{t}" for t in term_names]
                + [f"I_{t}" for t in term_names]
                + [f"Idisp_{t}" for t in term_names]
            )
            for k in range(tr_res.t.size):
                writer.writerow(
                    [f"{tr_res.t[k]:.8e}"]
                    + [f"{tr_res.biases[t][k]:.6g}" for t in term_names]
                    + [f"{tr_res.currents[t][k]:.8e}" for t in term_names]
                    + [f"{tr_res.displacement_currents[t][k]:.8e}" for t in term_names]
                )

        i_sum = sum(tr_res.currents[t] for t in term_names)
        metrics = {
            "n_steps": float(tr_res.t.size - 1),
            "n_rejected": float(tr_res.n_rejected),
            "max_kcl_err_A": float(np.max(np.abs(i_sum))),
            "t_end_s": float(tr_res.t[-1]),
        }
        return FlowNodeResult(
            node_id=node_id,
            params=params_record,
            device_type=device_type,
            bias_terminal="time",
            bias_values=[float(v) for v in tr_res.t],
            currents={t: [float(v) for v in tr_res.currents[t]] for t in term_names},
            metrics=metrics,
            converged=tr_res.converged,
            elapsed_s=elapsed,
            csv_path=str(csv_path),
            settings={"device": dev_p, "physics": phys_p, "solve": sol_p, "mode": "transient"},
        )

    def _execute_ac(
        self,
        node_id: str,
        device_type: str,
        dev_p: dict[str, Any],
        phys_p: dict[str, Any],
        sol_p: dict[str, Any],
        params_record: dict[str, Any],
        out_dir: Path,
        mesh: Mesh2D,
        cfg: SolverConfig,
        solver: DeviceSolver2D,
        fixed: dict[str, float],
        trap_specs: list[TrapSpec] | None,
        t0: float,
    ) -> FlowNodeResult:
        ac_step = dict(sol_p.get("ac", {}))
        terminal = str(ac_step.get("terminal", "gate"))
        start = float(ac_step.get("start", -2.0))
        stop = float(ac_step.get("stop", 2.0))
        steps = int(ac_step.get("steps", 17))
        freq_hz = float(ac_step.get("freq_hz", 1.0e6))
        values = np.linspace(start, stop, steps)

        ac = ACSolver2D(solver, traps=trap_specs)
        cv = ac.sweep_cv(terminal, values, freq_hz=freq_hz, fixed_biases=fixed, reset_equilibrium=True)
        elapsed = time.perf_counter() - t0

        csv_path = out_dir / f"{node_id}_ac_cv.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([f"V_{terminal}", f"C_{terminal}_F", f"G_{terminal}_S"])
            for k in range(values.size):
                writer.writerow([f"{values[k]:.6g}", f"{cv.C[k]:.8e}", f"{cv.G[k]:.8e}"])

        metrics = {
            "freq_hz": freq_hz,
            "C_max_F": float(np.max(cv.C)),
            "C_min_F": float(np.min(cv.C)),
        }
        return FlowNodeResult(
            node_id=node_id,
            params=params_record,
            device_type=device_type,
            bias_terminal=terminal,
            bias_values=[float(v) for v in values],
            currents={terminal: [float(v) for v in cv.C]},
            metrics=metrics,
            converged=cv.converged,
            elapsed_s=elapsed,
            csv_path=str(csv_path),
            settings={"device": dev_p, "physics": phys_p, "solve": sol_p, "mode": "ac"},
        )
@_notes_deferred
def run_deck_file(
    deck_path: str | Path,
    output_root: str | Path = "results",
    params: dict[str, Any] | None = None,
    export_plt: bool = False,
    export_vtk: bool = False,
    *,
    jobs: int | None = None,
    threads_per_worker: int | None = None,
) -> FlowRunResult:
    """Convenience entry point to run .toml, .otd, .otp, or existing TCAD .cmd decks."""
    p = Path(deck_path)
    suf = p.suffix.lower()
    if suf in (".cmd", ".otp"):
        from simtcad.compat.loader import run_compatible_deck
        return run_compatible_deck(
            p,
            output_root=output_root,
            params=params,
            export_plt_flag=export_plt,
            export_vtk_flag=export_vtk,
        )
    runner = FlowRunner(output_root=output_root)
    if suf == ".toml":
        parallel_kw: dict[str, Any] = {}
        if jobs is not None:
            parallel_kw["jobs"] = jobs
        if threads_per_worker is not None:
            parallel_kw["threads_per_worker"] = threads_per_worker
        result = runner.run_toml(p, extra_params=params, **parallel_kw)
    elif suf == ".otd":
        # A native deck describes a single simulation; its bias points remain sequential.
        _resolve_parallel_options({}, jobs, threads_per_worker)
        result = runner.run_native(p, params=params)
    else:
        raise ValueError(f"Unsupported deck extension: {p.suffix!r} (expected .toml, .otd, .otp, or .cmd)")

    # Preserve the exact input for reproducible reports, even if the original deck changes.
    out = Path(result.output_dir)
    snapshots = []
    deck_copy = out / f"input_deck{p.suffix.lower()}"
    deck_copy.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    snapshots.append(deck_copy.name)
    if p.suffix.lower() == ".otd":
        from simtcad.deck.parser import substitute_params
        from simtcad.device.breakdown_deck import extract_breakdown_steps
        parsed = parse_device_deck(extract_breakdown_steps(substitute_params(p.read_text(encoding="utf-8"), params))[0], params=params)
        if "structure" in parsed.workspace:
            linked = (p.parent / str(parsed.workspace["structure"])).resolve()
            if linked.is_file():
                struct_copy = out / "input_structure.ots"
                struct_copy.write_text(linked.read_text(encoding="utf-8"), encoding="utf-8")
                snapshots.append(struct_copy.name)
    manifest_path = Path(result.manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["deck_snapshots"] = snapshots
    if export_plt or export_vtk:
        from simtcad.compat.exporters import export_iv_plt_from_csv, export_vtk as _export_vtk
        exports: dict[str, list[str]] = {"plt": [], "vtk": []}
        for node in result.nodes:
            if export_plt and node.csv_path and Path(node.csv_path).is_file():
                plt_out = Path(node.csv_path).with_suffix(".plt")
                export_iv_plt_from_csv(node.csv_path, plt_out)
                exports["plt"].append(str(plt_out))
            if export_vtk and node.fields_path and Path(node.fields_path).is_file():
                vtu_out = Path(node.fields_path).with_suffix(".vtu")
                _export_vtk(vtu_out, node.fields_path)
                exports["vtk"].append(str(vtu_out))
        manifest["exports"] = exports
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return result
