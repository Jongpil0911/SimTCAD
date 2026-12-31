"""Data model, Structure2D round-trip converters, and local solver runner for the browser editor."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from simtcad.compat.structure_loader import load_sde_structure
from simtcad.design import Structure2D
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig


AVAILABLE_MATERIALS: list[str] = ["Si", "SiO2", "SiN", "GaN", "AlGaN", "SiC", "Ge", "GaAs"]


PRESETS: dict[str, dict[str, Any]] = {
    "pn_diode_2d": {
        "format": "simtcad-editor",
        "version": 1,
        "name": "pn_diode_2d",
        "units": "um",
        "width": 1.0,
        "regions": [
            {"name": "silicon", "kind": "rect", "p0": [0.0, 0.0], "p1": [1.0, 0.5], "material": "Si", "priority": 0},
        ],
        "dopings": [
            {"target": [0.0, 0.0, 0.5, 0.5], "species": "boron", "profile": "uniform", "conc": 1e17, "closed": {"x1": False}},
            {"target": [0.5, 0.0, 1.0, 0.5], "species": "phosphorus", "profile": "uniform", "conc": 1e17},
        ],
        "contacts": [
            {"name": "anode", "kind": "ohmic", "side": "left"},
            {"name": "cathode", "kind": "ohmic", "side": "right"},
        ],
        "mesh": {
            "max_size": 0.05,
            "max_size_x": 0.04,
            "max_size_y": 0.1,
            "refinements": [
                {"box": [0.42, 0.0, 0.58, 0.5], "max_size": 0.02},
            ],
        },
    },
    "nmos_2d": {
        "format": "simtcad-editor",
        "version": 1,
        "name": "planar_nmos_2d",
        "units": "um",
        "width": 1.0,
        "regions": [
            {"name": "body", "kind": "rect", "p0": [0.0, 0.0], "p1": [1.0, 0.5], "material": "Si", "priority": 0},
            {"name": "gate_ox", "kind": "rect", "p0": [0.3, -0.02], "p1": [0.7, 0.0], "material": "SiO2", "priority": 1},
        ],
        "dopings": [
            {"target": "body", "species": "boron", "profile": "uniform", "conc": 1e17},
            {"target": [0.0, 0.0, 0.3, 0.12], "species": "arsenic", "profile": "uniform", "conc": 1e19},
            {"target": [0.7, 0.0, 1.0, 0.12], "species": "arsenic", "profile": "uniform", "conc": 1e19},
        ],
        "contacts": [
            {"name": "source", "kind": "ohmic", "side": "top", "span": [0.0, 0.25]},
            {"name": "drain", "kind": "ohmic", "side": "top", "span": [0.75, 1.0]},
            {"name": "gate", "kind": "gate", "at": [0.3, -0.02, 0.7, -0.02]},
            {"name": "substrate", "kind": "ohmic", "side": "bottom"},
        ],
        "mesh": {
            "max_size": 0.05,
            "refinements": [
                {"box": [0.25, -0.02, 0.75, 0.15], "max_size": 0.025},
            ],
        },
    },
    "schottky_2d": {
        "format": "simtcad-editor",
        "version": 1,
        "name": "schottky_diode_2d",
        "units": "um",
        "width": 1.0,
        "regions": [
            {"name": "drift", "kind": "rect", "p0": [0.0, 0.0], "p1": [1.0, 0.6], "material": "Si", "priority": 0},
        ],
        "dopings": [
            {"target": "drift", "species": "phosphorus", "profile": "uniform", "conc": 5e16},
        ],
        "contacts": [
            {"name": "anode", "kind": "schottky", "side": "top", "workfunction": 4.8},
            {"name": "cathode", "kind": "ohmic", "side": "bottom"},
        ],
        "mesh": {
            "max_size": 0.05,
            "refinements": [],
        },
    },
}


def editor_model_to_structure(data: dict[str, Any]) -> Structure2D:
    """Convert an EditorModel dictionary into a native SimTCAD Structure2D."""
    s = Structure2D(
        name=str(data.get("name", "structure")),
        units=str(data.get("units", "um")),
        width=float(data.get("width", 1.0)),
    )

    for reg in data.get("regions", []):
        kind = str(reg.get("kind", "rect")).lower()
        name = str(reg["name"])
        mat = reg.get("material", "Si")
        prio = reg.get("priority", None)
        if kind == "polygon":
            pts = [[float(p[0]), float(p[1])] for p in reg["points"]]
            s.polygon(name, pts, material=mat, priority=prio)
        else:
            p0 = [float(reg["p0"][0]), float(reg["p0"][1])]
            p1 = [float(reg["p1"][0]), float(reg["p1"][1])]
            s.rect(name, p0, p1, material=mat, priority=prio)

    for d in data.get("dopings", []):
        target = d["target"]
        if isinstance(target, list):
            target = tuple(float(v) for v in target)
        species = str(d.get("species", "phosphorus"))
        profile = str(d.get("profile", "uniform")).lower()
        kw: dict[str, Any] = {"profile": profile}
        if d.get("closed"):
            kw["closed"] = {str(k): bool(v) for k, v in d["closed"].items()}
        if d.get("combine") and d["combine"] != "add":
            kw["combine"] = str(d["combine"])
        if profile == "uniform":
            conc = float(d.get("conc", d.get("peak", 1e16)))
            s.dope(target, species, conc, **kw)
        elif profile == "gaussian":
            kw["peak"] = float(d.get("peak", d.get("conc", 1e18)))
            kw["center"] = tuple(float(v) for v in d["center"])
            sig = d["sigma"]
            kw["sigma"] = float(sig) if np.isscalar(sig) else tuple(None if v is None else float(v) for v in sig)
            s.dope(target, species, **kw)
        elif profile == "erf":
            kw["peak"] = float(d.get("peak", d.get("conc", 1e18)))
            kw["position"] = float(d["position"])
            kw["sigma"] = float(d["sigma"])
            kw["axis"] = str(d.get("axis", "y"))
            kw["side"] = str(d.get("side", "-"))
            s.dope(target, species, **kw)

    for c in data.get("contacts", []):
        kw_c: dict[str, Any] = {"kind": str(c.get("kind", "ohmic"))}
        if c.get("side") is not None:
            kw_c["side"] = str(c["side"])
            if c.get("span") is not None:
                kw_c["span"] = (float(c["span"][0]), float(c["span"][1]))
        elif c.get("at") is not None:
            kw_c["at"] = tuple(float(v) for v in c["at"])
        elif c.get("on") is not None:
            kw_c["on"] = str(c["on"])
        if c.get("workfunction") is not None:
            kw_c["workfunction"] = float(c["workfunction"])
        if c.get("workfunction_shift"):
            kw_c["workfunction_shift"] = float(c["workfunction_shift"])
        if c.get("barrier") is not None:
            kw_c["barrier"] = float(c["barrier"])
        s.contact(str(c["name"]), **kw_c)

    mesh_cfg = data.get("mesh", {})
    if any(mesh_cfg.get(k) is not None for k in ("max_size", "max_size_x", "max_size_y")):
        s.mesh(
            max_size=mesh_cfg.get("max_size"),
            max_size_x=mesh_cfg.get("max_size_x"),
            max_size_y=mesh_cfg.get("max_size_y"),
        )
    for ref in mesh_cfg.get("refinements", []):
        box = tuple(float(v) for v in ref["box"])
        s.refine(
            box,
            float(ref["max_size"]),
            max_size_x=ref.get("max_size_x"),
            max_size_y=ref.get("max_size_y"),
        )

    return s


def structure_to_editor_model(s: Structure2D) -> dict[str, Any]:
    """Convert a native Structure2D back into an EditorModel dictionary."""
    d = s.to_dict()
    regions: list[dict[str, Any]] = []
    dopings: list[dict[str, Any]] = []
    contacts: list[dict[str, Any]] = []
    mesh: dict[str, Any] = {"max_size": None, "max_size_x": None, "max_size_y": None, "refinements": []}

    for op in d.get("operations", d.get("ops", [])):
        fn = op.get("method", op.get("op"))
        args = op.get("args", [])
        kw = op.get("kwargs", {})
        if fn == "rect":
            regions.append({
                "name": args[0],
                "kind": "rect",
                "p0": [float(args[1][0]), float(args[1][1])],
                "p1": [float(args[2][0]), float(args[2][1])],
                "material": kw.get("material", "Si"),
                "priority": kw.get("priority", None),
            })
        elif fn == "polygon":
            regions.append({
                "name": args[0],
                "kind": "polygon",
                "points": [[float(p[0]), float(p[1])] for p in args[1]],
                "material": kw.get("material", "Si"),
                "priority": kw.get("priority", None),
            })
        elif fn == "dope":
            tgt = args[0]
            if isinstance(tgt, dict):
                tgt = tgt.get("$region", tgt.get("__region__", tgt.get("region", tgt)))
            entry: dict[str, Any] = {
                "target": list(tgt) if isinstance(tgt, (list, tuple)) else tgt,
                "species": args[1],
                "profile": kw.get("profile", "uniform"),
            }
            if "conc" in kw:
                entry["conc"] = float(kw["conc"])
            if "peak" in kw:
                entry["peak"] = float(kw["peak"])
            for k in ("center", "sigma", "position", "axis", "side", "closed", "combine"):
                if k in kw and kw[k] is not None:
                    entry[k] = kw[k]
            dopings.append(entry)
        elif fn == "contact":
            c_entry: dict[str, Any] = {"name": args[0], "kind": kw.get("kind", "ohmic")}
            if "side" in kw:
                c_entry["side"] = kw["side"]
                if "span" in kw and kw["span"] is not None:
                    c_entry["span"] = list(kw["span"])
            elif "at" in kw:
                c_entry["at"] = list(kw["at"])
            elif "on" in kw:
                on_v = kw["on"]
                c_entry["on"] = on_v.get("$region", on_v.get("__region__", on_v.get("region", on_v))) if isinstance(on_v, dict) else on_v
            for k in ("workfunction", "workfunction_shift", "barrier"):
                if k in kw and kw[k] is not None:
                    c_entry[k] = kw[k]
            contacts.append(c_entry)
        elif fn == "mesh":
            for k in ("max_size", "max_size_x", "max_size_y"):
                if kw.get(k) is not None:
                    mesh[k] = float(kw[k])
        elif fn == "refine":
            box = args[0]
            if isinstance(box, dict):
                box = box.get("$region", box.get("__region__", box.get("region", box)))
            r_entry: dict[str, Any] = {"box": list(box) if isinstance(box, (list, tuple)) else box, "max_size": float(args[1])}
            if kw.get("max_size_x") is not None:
                r_entry["max_size_x"] = float(kw["max_size_x"])
            if kw.get("max_size_y") is not None:
                r_entry["max_size_y"] = float(kw["max_size_y"])
            mesh["refinements"].append(r_entry)

    return {
        "format": "simtcad-editor",
        "version": 1,
        "name": d.get("name", "structure"),
        "units": d.get("units", "um"),
        "width": float(d.get("width", 1.0)),
        "regions": regions,
        "dopings": dopings,
        "contacts": contacts,
        "mesh": mesh,
    }


def export_editor_formats(data: dict[str, Any]) -> dict[str, str]:
    """Export an EditorModel to native .ots JSON, reproducible Python script, and TOML deck."""
    s = editor_model_to_structure(data)
    ots_str = json.dumps(s.to_dict(), indent=2)
    py_script = s.to_script()
    name = s.name
    contact_names = [c["name"] for c in data.get("contacts", [])]
    bias_lines = "\n".join(f'{c} = 0.0' for c in contact_names) or "# no contacts defined"
    deck_toml = (
        f'[simulation]\n'
        f'name = "{name}"\n'
        f'structure = "{name}.ots"\n'
        f'temperature = 300.0\n\n'
        f'[bias]\n'
        f'{bias_lines}\n'
    )
    return {
        "ots_json": ots_str,
        "python_script": py_script,
        "deck_toml": deck_toml,
    }


def import_editor_payload(payload: str, fmt: str = "auto") -> dict[str, Any]:
    """Import .ots JSON, simtcad-editor JSON, or Scheme-style *_dvs.cmd structure script."""
    text = payload.strip()
    detected = fmt.lower()
    if detected == "auto":
        detected = "json" if text.startswith("{") else "sde"

    if detected in ("json", "ots", "editor"):
        obj = json.loads(text)
        if obj.get("format") == "simtcad-structure":
            s = Structure2D.from_dict(obj)
            return structure_to_editor_model(s)
        if obj.get("format") == "simtcad-editor" or "regions" in obj:
            s = editor_model_to_structure(obj)
            return structure_to_editor_model(s)
        raise ValueError("Unrecognized JSON structure format (expected simtcad-structure or simtcad-editor).")

    if detected in ("sde", "cmd", "dvs"):
        loaded = load_sde_structure(text)
        return structure_to_editor_model(loaded.structure)

    raise ValueError(f"Unsupported import format: {fmt!r}")


def preview_editor_mesh(data: dict[str, Any]) -> dict[str, Any]:
    """Build the 2D structured mesh and return grid coordinates & counts."""
    s = editor_model_to_structure(data)
    mesh = s.build(check=True)
    return {
        "nx": int(mesh.nx),
        "ny": int(mesh.ny),
        "n_nodes": int(mesh.nx * mesh.ny),
        "x_um": (mesh.x * 1e4).tolist(),
        "y_um": (mesh.y * 1e4).tolist(),
        "contacts": list(mesh.contacts.keys()),
    }


def _state_to_vtk_text(state: Any) -> str:
    """Serialize a 2D solver state to VTK XML (.vtu) text via the shared VTK exporter."""
    import tempfile
    from pathlib import Path

    from simtcad.io.vtk_export import export_vtk

    with tempfile.TemporaryDirectory() as td:
        out = export_vtk(state, Path(td) / "editor_result.vtu")
        return Path(out).read_text(encoding="utf-8")


def run_editor_simulation(
    data: dict[str, Any],
    bias: dict[str, float] | None = None,
    sweep: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run local DeviceSolver2D on the edited structure and return fields + terminal currents."""
    s = editor_model_to_structure(data)
    mesh = s.build(check=True)
    cfg = SolverConfig(verbose=False)
    solver = DeviceSolver2D(mesh, config=cfg)
    state = solver.solve_equilibrium()

    biases = {str(k): float(v) for k, v in (bias or {}).items()}
    iv_points: list[dict[str, float]] = []

    if sweep and sweep.get("contact"):
        c_name = str(sweep["contact"])
        v_start = float(sweep.get("v_start", 0.0))
        v_stop = float(sweep.get("v_stop", 0.6))
        n_steps = max(2, min(int(sweep.get("n_steps", 7)), 41))
        for v in np.linspace(v_start, v_stop, n_steps):
            b_step = dict(biases)
            b_step[c_name] = float(v)
            state = solver.solve_bias(b_step)
            i_val = float(state.currents.get(c_name, 0.0))
            iv_points.append({"V": float(v), "I_A_cm": i_val})
    elif biases:
        state = solver.solve_bias(biases)

    vtk_vtu = _state_to_vtk_text(state)

    psi_2d = state.psi.reshape(mesh.ny, mesh.nx)
    n_2d = np.log10(np.maximum(state.n.reshape(mesh.ny, mesh.nx), 1.0))
    p_2d = np.log10(np.maximum(state.p.reshape(mesh.ny, mesh.nx), 1.0))

    return {
        "converged": bool(state.converged),
        "iterations": int(state.iterations),
        "nx": int(mesh.nx),
        "ny": int(mesh.ny),
        "x_um": (mesh.x * 1e4).tolist(),
        "y_um": (mesh.y * 1e4).tolist(),
        "currents_A_cm": {str(k): float(v) for k, v in state.currents.items()},
        "iv_sweep": iv_points,
        "psi_min_V": float(np.min(psi_2d)),
        "psi_max_V": float(np.max(psi_2d)),
        "psi_2d": np.round(psi_2d, 5).tolist(),
        "log10_n_2d": np.round(n_2d, 3).tolist(),
        "log10_p_2d": np.round(p_2d, 3).tolist(),
        "vtk_vtu": vtk_vtu,
        "vtk_export_note": "vtk_vtu holds the last bias point as VTK XML (.vtu) for ParaView; "
                           "'simtcad export-vtk' writes the same format from saved results.",
    }
