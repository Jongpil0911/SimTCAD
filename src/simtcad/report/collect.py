"""Collect persisted SimTCAD simulation, validation, and benchmark results."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from simtcad.constants import MaterialParams
from simtcad.device.analytic import (
    extract_diode_ideality, extract_hemt_metrics, extract_mosfet_metrics, mosfet_analytic_vth,
    mosfet_square_law, shockley_diode_current,
)
from simtcad.materials import algan_material, ambacher_2deg_ns

SECRET_KEY = re.compile(r"(api[_-]?key|password|passwd|secret|access[_-]?token|authorization)", re.I)


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): ("[REDACTED]" if SECRET_KEY.search(str(k)) else clean(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, Path):
        return str(value)
    return value


def number(v: Any) -> float | None:
    if v is None or v == "" or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def redact_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if SECRET_KEY.search(line) and ("=" in line or ":" in line):
            sep = "=" if "=" in line else ":"
            line = line.split(sep, 1)[0] + sep + " [REDACTED]"
        lines.append(line)
    return "\n".join(lines)


def relative_error(a, b, mask=None) -> float | None:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        return None
    m = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        m &= mask
    if not np.any(m):
        return None
    return float(np.max(np.abs(a[m] - b[m]) / np.maximum(np.abs(b[m]), 1e-30)))


def _resolve_local(recorded: str, base: Path) -> Path | None:
    if not recorded:
        return None
    name = Path(str(recorded).replace("\\", "/")).name
    local = base / name
    if local.is_file():
        return local
    p = Path(recorded)
    if not p.is_absolute():
        candidate = base / p
        if candidate.is_file():
            return candidate
    # Support older manifests after moving the whole results directory.
    return p if p.is_file() else None


def _read_json(path: Path, warnings: list[str]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(f"{path.name}: {type(exc).__name__}")
        return None


def _curves_from_csv(path: Path) -> tuple[str, list[dict]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if not fields:
        return "", []
    vkey = fields[0]
    terminal = vkey[2:] if vkey.startswith("V_") else vkey
    v = [number(r.get(vkey)) for r in rows]
    curves = []
    for key in fields[1:]:
        if key.startswith("I_"):
            curves.append({
                "label": key, "terminal": key[2:], "sweep": terminal,
                "voltage": v, "current": [number(r.get(key)) for r in rows],
            })
    return terminal, curves


def _primary(device: str, curves: list[dict]) -> dict | None:
    preferred = "anode" if device == "pn_diode" else "drain"
    return next((c for c in curves if c["terminal"] == preferred), curves[0] if curves else None)


def _extract(device: str, curves: list[dict], settings: dict) -> dict:
    c = _primary(device, curves)
    if not c:
        return {}
    v = np.array([np.nan if x is None else x for x in c["voltage"]], dtype=float)
    i = np.array([np.nan if x is None else x for x in c["current"]], dtype=float)
    mask = np.isfinite(v) & np.isfinite(i)
    v, i = v[mask], np.abs(i[mask])
    if v.size < 2:
        return {}
    order = np.argsort(v, kind="stable")
    v, i = v[order], i[order]
    unique = np.concatenate(([True], np.diff(v) > 0))
    v, i = v[unique], i[unique]
    if v.size < 2:
        return {}
    dev = settings.get("device", {})
    phys = settings.get("physics", {})
    out: dict[str, Any] = {}
    try:
        if device == "pn_diode":
            n, i0 = extract_diode_ideality(v, i, mat=MaterialParams(T=float(phys.get("T", 300.0))))
            out = {"ideality_factor": n, "I0_A_per_cm": i0, "I_max_A_per_cm": float(np.max(i))}
        elif device == "mosfet" and c["sweep"] == "gate":
            vd = float(settings.get("solve", {}).get("fixed_biases", {}).get("drain", 0.05))
            m = extract_mosfet_metrics(
                v, i, vd, W_cm=float(settings.get("width_cm", 1.0)),
                L_cm=float(dev.get("L_gate_um", 1.0)) * 1e-4,
            )
            out = {
                "vth_extrap_V": m.vth_extrap, "vth_cc_V": m.vth_const_curr,
                "ss_mV_dec": m.ss_mv_dec, "i_on_A_per_cm": m.i_on,
                "i_off_A_per_cm": m.i_off, "ion_ioff_ratio": m.ion_ioff_ratio,
            }
        elif device.startswith("gan_hemt") and c["sweep"] == "gate":
            vd = float(settings.get("solve", {}).get("fixed_biases", {}).get("drain", 0.1))
            hm = extract_hemt_metrics(v, i, vd, W_cm=float(settings.get("width_cm", 1.0)))
            out = {
                "vth_max_gm_V": hm.vth_max_gm, "vth_1mA_mm_V": hm.vth_const_curr,
                "gm_max_mS_mm": hm.gm_max_ms_mm, "id_max_A_mm": hm.id_max_a_mm,
                "ss_mV_dec": hm.ss_mv_dec, "ion_ioff_ratio": hm.ion_ioff_ratio,
            }
    except (ValueError, ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError, OverflowError):
        return {}
    return clean(out)


def _analytic(sim: dict) -> list[dict]:
    settings = sim.get("settings") or {}
    if not settings:
        return []
    device = sim["device_type"]
    dev, phys, sol = settings.get("device", {}), settings.get("physics", {}), settings.get("solve", {})
    c = _primary(device, sim["curves"])
    if not c:
        return []
    rows: list[dict] = []
    try:
        mat = MaterialParams(**{
            ("T" if k == "T" else k): float(phys[k])
            for k in ("T", "tau_n", "tau_p", "mu_n0", "mu_p0") if k in phys
        })
        v = np.array(c["voltage"], dtype=float)
        i = np.array(c["current"], dtype=float)
        width = float(settings.get("width_cm", 1.0))
        if device == "pn_diode" and c["sweep"] == "anode":
            length = float(dev.get("length_um", 2.0)) * 1e-4
            junction = float(dev.get("junction_um", 1.0)) * 1e-4
            height = float(dev.get("height_um", 0.5)) * 1e-4
            ref = shockley_diode_current(
                v, float(dev.get("Na", 1e16)), float(dev.get("Nd", 1e16)),
                junction, length - junction, height * width, mat=mat,
            )
            err = relative_error(i, ref, (v >= 0.15) & (v <= 0.50))
            rows.append({"item": sim["id"], "metric": "max_rel_err_0.15_to_0.50V",
                         "reference": "Shockley", "value": err})
        elif device == "mosfet" and c["sweep"] == "gate":
            na = float(dev.get("Na_sub", 1e17))
            tox = float(dev.get("t_ox_nm", 5.0)) if "t_ox_nm" in dev else None
            if tox is None:
                import inspect
                from simtcad.geom import build_mosfet_2d

                tox = float(inspect.signature(build_mosfet_2d).parameters["t_ox_nm"].default)
            wf = float(dev.get("workfunction_shift", 0.0))
            vth = mosfet_analytic_vth(na, tox * 1e-7, wf, mat)
            measured = number(sim["metrics"].get("vth_cc_V"))
            if measured is not None:
                rows.append({
                    "item": sim["id"], "metric": "vth_cc_V", "reference": "MOS capacitor analytic",
                    "value": measured, "reference_value": vth,
                    "difference": measured - vth,
                })
            vd = float(sol.get("fixed_biases", {}).get("drain", 0.05))
            ref = mosfet_square_law(
                v, vd, width, float(dev.get("L_gate_um", 1.0)) * 1e-4, tox * 1e-7,
                na, mat.mu_n0, wf, mat=mat,
            )
            err = relative_error(np.abs(i), ref, (v > vth + 0.2) & (ref > 0))
            rows.append({"item": sim["id"], "metric": "max_rel_err_above_threshold",
                         "reference": "MOSFET square law", "value": err})
        elif device in ("gan_hemt", "gan_hemt_dmode"):
            al_x = float(dev.get("al_fraction", 0.25))
            t_bar = float(dev.get("t_bar_nm", 22.0)) * 1e-7
            wf = float(dev.get("gate_workfunction_eV", 5.15))
            algan = algan_material(al_x, T=float(phys.get("T", 300.0)))
            phi_b = float(dev.get("gate_barrier_eV", wf - algan.chi))
            pol_s = float(phys.get("polarization_scale", dev.get("polarization_scale", 1.0)))
            ns_amb = ambacher_2deg_ns(al_x, t_bar, phi_b, polarization_scale=pol_s, E_F_eV=0.10)
            ns_sim = number(sim["metrics"].get("ns_eq_cm2"))
            if ns_sim is not None and ns_amb > 0:
                rows.append({
                    "item": sim["id"], "metric": "ns_eq_cm2", "reference": "Ambacher 1D charge-control",
                    "value": ns_sim, "reference_value": ns_amb,
                    "difference": ns_sim - ns_amb,
                })
    except (ValueError, TypeError, ZeroDivisionError, FloatingPointError, OverflowError, KeyError):
        return rows
    return clean([r for r in rows if r.get("value") is not None])


def _legacy_settings(manifest: dict, node: dict, base: Path) -> tuple[dict, dict]:
    """Best-effort reconstruction for results created before report snapshots existed."""
    from simtcad.flow.runner import FlowRunner, _build_mesh_from_spec
    from simtcad.deck.parser import parse_device_deck, parse_structure_deck
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    recorded = manifest.get("deck_path", "")
    if not recorded:
        return {}, {}
    p = Path(recorded)
    if not p.is_file():
        return {}, {}
    try:
        params = node.get("params") or {}
        device = node.get("device_type") or manifest.get("device_type", "pn_diode")
        if p.suffix == ".toml":
            cfg = tomllib.loads(p.read_text(encoding="utf-8"))
            dev = dict(cfg.get("device", {}))
            dev.pop("type", None)
            phys = dict(cfg.get("physics", {}))
            sol = dict(cfg.get("solve", {}))
            for k, val in params.items():
                if k in ("mobility_model", "enable_srh", "enable_auger", "T", "tau_n", "tau_p", "mu_n0", "mu_p0"):
                    phys[k] = val
                elif k in ("terminal", "start", "stop", "steps", "fixed_biases"):
                    sol[k] = val
                else:
                    dev[k] = val
        else:
            d = parse_device_deck(p.read_text(encoding="utf-8"), params=params or None)
            dev = {}
            if "structure" in d.workspace:
                linked = p.parent / str(d.workspace["structure"])
                sd = parse_structure_deck(linked.read_text(encoding="utf-8"), params=params or None)
                dev.update(FlowRunner._structure_deck_to_params(device, sd))
            dev.update({k: val for k, val in d.workspace.items()
                        if k not in ("name", "device_type", "structure", "output_dir")})
            phys = dict(d.models)
            sol = {"fixed_biases": {n: float(t.get("bias", 0)) for n, t in d.terminals.items()}}
        mesh = _build_mesh_from_spec(device, dev)
        stats = {"nodes": int(mesh.n_nodes), "nx": mesh.nx, "ny": mesh.ny,
                 "cells": int(mesh.cell_region.size), "reconstructed": True}
        return {"device": dev, "physics": phys, "solve": sol, "width_cm": float(mesh.width)}, stats
    except (OSError, ValueError, TypeError, KeyError):
        return {}, {}


def _load_fields(path: Path | None, warnings: list[str]) -> dict | None:
    if path is None:
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: np.array(z[k]) for k in z.files}
    except (OSError, ValueError, KeyError) as exc:
        warnings.append(f"{path.name}: {type(exc).__name__}")
        return None


def _flatten(obj: Any, prefix: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("figures", "plots"):
                continue
            yield from _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (str, int, float, bool)) or obj is None:
        yield prefix, obj


def _benchmark_curves(iv: dict) -> list[dict]:
    out = []
    if "va" in iv:
        out.append({"label": "I_anode", "terminal": "anode", "sweep": "anode",
                    "voltage": iv["va"], "current": iv.get("i_anode", [])})
    if "vg" in iv:
        out.append({"label": "Id-Vg", "terminal": "drain", "sweep": "gate",
                    "voltage": iv["vg"], "current": iv.get("id_vg", [])})
    if "vd" in iv:
        for vg, current in (iv.get("id_vd") or {}).items():
            out.append({"label": f"Id-Vd (Vg={vg} V)", "terminal": "drain", "sweep": "drain",
                        "voltage": iv["vd"], "current": current})
    return out


def collect(run_dir: str | Path, benchmark: str | Path | None = None,
            validation: str | Path | None = None) -> dict:
    source = Path(run_dir).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    root = source if source.is_dir() else source.parent
    data: dict[str, Any] = {
        "name": source.stem if source.is_file() else source.name,
        "decks": [], "simulations": [], "validation": [], "benchmarks": [],
        "existing_figures": [], "warnings": [],
    }
    warnings = data["warnings"]

    def scan(base: Path) -> list[Path]:
        if base.is_file():
            return [base]
        files = []
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(base)
            if any(part.startswith("report_") or part in ("_worker", ".git", ".venv", "__pycache__")
                   for part in rel.parts[:-1]):
                continue
            if base.is_dir() and any((parent / ".simtcad-report.json").is_file()
                                     for parent in p.parents if parent != base and parent.is_relative_to(base)):
                continue
            if p.is_file():
                files.append(p)
        return files

    files = scan(source)
    if benchmark:
        bp = Path(benchmark).expanduser().resolve()
        if not bp.exists():
            raise FileNotFoundError(f"Benchmark path not found: {benchmark}")
        files.extend(scan(bp))
    if validation:
        vp = Path(validation).expanduser().resolve()
        if not vp.exists():
            raise FileNotFoundError(f"Validation path not found: {validation}")
        files.extend(scan(vp))
    files = list(dict.fromkeys(files))

    def relname(p: Path) -> str:
        try:
            return p.relative_to(root).as_posix()
        except ValueError:
            return p.name

    seen_csv: set[Path] = set()
    benchmark_stems: set[tuple[Path, str]] = set()
    for p in files:
        if p.name == "manifest.json":
            m = _read_json(p, warnings)
            if not isinstance(m, dict) or not isinstance(m.get("nodes"), list):
                continue
            base = p.parent
            prefix = base.relative_to(root).as_posix() if base != root and base.is_relative_to(root) else ""
            prefix = (prefix + "/") if prefix and prefix != "." else ""
            deck_files = [base / Path(n).name for n in m.get("deck_snapshots", [])]
            deck_found = False
            for dp in deck_files:
                if dp.is_file():
                    data["decks"].append({"source": prefix + dp.name,
                                          "content": redact_text(dp.read_text(encoding="utf-8"))})
                    deck_found = True
            if not deck_found and m.get("deck_path"):
                dp = Path(m["deck_path"])
                if dp.is_file():
                    data["decks"].append({"source": dp.name, "legacy": True,
                                          "content": redact_text(dp.read_text(encoding="utf-8"))})
            for node in m["nodes"]:
                device = str(node.get("device_type") or m.get("device_type", "pn_diode"))
                cp = _resolve_local(node.get("csv_path", ""), base)
                curves = []
                terminal = str(node.get("bias_terminal", ""))
                if cp:
                    terminal, curves = _curves_from_csv(cp)
                    seen_csv.add(cp.resolve())
                else:
                    warnings.append(f"{prefix}{node.get('node_id', '')}: I-V CSV not found")
                settings = node.get("settings") or {}
                mesh = node.get("mesh_stats") or {}
                if not settings:
                    settings, legacy_mesh = _legacy_settings(m, node, base)
                    mesh = mesh or legacy_mesh
                metrics = dict(node.get("metrics") or {})
                extracted = _extract(device, curves, settings)
                for k, v in extracted.items():
                    metrics.setdefault(k, v)
                sim = {
                    "id": prefix + str(node.get("node_id", "node")),
                    "project": str(m.get("project_name", base.name)),
                    "device_type": device, "params": node.get("params") or {},
                    "terminal": terminal, "curves": curves, "metrics": clean(metrics),
                    "converged": node.get("converged"), "elapsed_s": node.get("elapsed_s"),
                    "mesh": mesh, "settings": settings,
                    "fields": _load_fields(_resolve_local(node.get("fields_path", ""), base), warnings),
                }
                data["simulations"].append(sim)
                data["validation"].extend(_analytic(sim))

        elif p.suffix.lower() == ".json":
            obj = _read_json(p, warnings)
            if not isinstance(obj, dict):
                continue
            if isinstance(obj.get("rows"), list) and isinstance(obj.get("meta"), dict):
                benchmark_stems.add((p.parent, p.stem))
                # Keep extension conflicts from hiding CSV: CSV has the same stem.
                _add_benchmark(data, relname(p), obj["meta"], obj["rows"])
            elif p.name.startswith("validation") or "validation" in [x.lower() for x in p.parts[-3:-1]]:
                for k, v in _flatten(obj):
                    data["validation"].append({"item": relname(p), "metric": k,
                                               "reference": "recorded validation", "value": clean(v)})

    for p in files:
        if p.suffix.lower() == ".csv":
            if p.name.startswith("bench_") and (p.parent, p.stem) not in benchmark_stems:
                with p.open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                _add_benchmark(data, relname(p), {}, rows)
            elif p.name.endswith("_iv.csv") and p.resolve() not in seen_csv:
                terminal, curves = _curves_from_csv(p)
                device = "pn_diode" if any(c["terminal"] == "anode" for c in curves) else "mosfet"
                data["simulations"].append({
                    "id": relname(p), "project": p.parent.name, "device_type": device,
                    "params": {}, "terminal": terminal, "curves": curves,
                    "metrics": _extract(device, curves, {}), "converged": None,
                    "elapsed_s": None, "mesh": {}, "settings": {}, "fields": None,
                })
        elif p.suffix.lower() == ".png" and (
            any(name == "validation" for name in p.parts[:-1])
            or (p.parent.name == "validation")
        ):
            data["existing_figures"].append(str(p))

    if not (data["simulations"] or data["benchmarks"] or data["validation"]):
        raise ValueError(f"No SimTCAD simulation, validation, or benchmark results found in {run_dir}")
    return data


def _add_benchmark(data: dict, source: str, meta: dict, rows: list[dict]) -> None:
    clean_rows = []
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        r = {k: v for k, v in raw.items() if k != "iv"}
        for k in ("nodes", "target_nodes", "wall_time_s", "peak_rss_mb", "max_rel_err_vs_devsim",
                  "max_rel_err_vs_superlu", "threads", "newton_iterations", "n_dof"):
            if k in r:
                num = number(r[k])
                r[k] = int(num) if num is not None and k in ("nodes", "target_nodes", "threads", "newton_iterations", "n_dof") else num
        if raw.get("iv"):
            r["_curves"] = _benchmark_curves(raw["iv"])
        clean_rows.append(clean(r))
        if raw.get("code") != "devsim" and r.get("max_rel_err_vs_devsim") is not None:
            data["validation"].append({
                "item": f"{source}: {r.get('device')} / {r.get('nodes')} / {r.get('backend')}",
                "metric": "max_rel_err_vs_devsim", "reference": "DEVSIM",
                "value": r["max_rel_err_vs_devsim"],
            })
    data["benchmarks"].append({"source": source, "meta": clean(meta), "rows": clean_rows})
