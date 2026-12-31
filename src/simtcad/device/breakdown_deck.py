"""SimTCAD deck support for avalanche / breakdown simulations.

Device deck (.otd) extensions (SimTCAD syntax, parsed by the existing parser):

    Models {
        avalanche_model = "van_overstraeten"   # van_overstraeten | okuto_crowell | chynoweth | none
        avalanche_material = "Si"              # Si | GaN
        avalanche_driving_force = "grad_quasi_fermi"   # default; option: electric_field
    }

    Sequence {
        Equilibrium { Poisson }
        Breakdown(terminal="drain", start=0.0, stop=60.0, compliance=1.0e-4,
                  method="voltage") { Coupled { Poisson Electron Hole } }
    }

``method`` may be "voltage" (adaptive voltage continuation), "resistor"
(load-line continuation, needs resistance=...) or "ionization_integral"
(post-processing BV without avalanche feedback).

The Sequence keyword ``Breakdown`` is not part of the base grammar, so the
deck text is pre-processed here: Breakdown statements are rewritten to
comments before the standard parser runs, and their arguments are recovered
from the original text.  No change to deck/parser.py is required.

Command line:
    python -m simtcad.device.breakdown_deck decks/mosfet_bv.otd [-o results]
    python -m simtcad.device.breakdown_deck --device-deck BV_des.cmd --structure structure_dvs.cmd
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from simtcad.constants import MaterialParams
from simtcad.deck.parser import parse_device_deck, parse_structure_deck, substitute_params
from simtcad.device.breakdown import (
    breakdown_curve,
    breakdown_sweep,
    build_abrupt_junction,
    ionization_integral_bv,
    resistor_sweep,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d

_BREAKDOWN_RE = re.compile(r"Breakdown\s*\((.*?)\)\s*(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})?", re.S)
_KV_RE = re.compile(r"(\w+)\s*=\s*(\"[^\"]*\"|[^,\s]+)")


def _coerce(v: str) -> Any:
    v = v.strip()
    if v.startswith('"') and v.endswith('"'):
        return v[1:-1]
    try:
        return float(v) if any(c in v for c in ".eE") else int(v)
    except ValueError:
        return v


def extract_breakdown_steps(text: str) -> tuple[str, list[dict[str, Any]]]:
    steps = []

    def repl(m: re.Match[str]) -> str:
        args = {k: _coerce(v) for k, v in _KV_RE.findall(m.group(1))}
        steps.append(args)
        return "# " + m.group(0).replace("\n", "\n# ")

    return _BREAKDOWN_RE.sub(repl, text), steps


def _mesh_for(device_type: str, p: dict[str, Any]):
    if device_type == "pn_diode":
        if str(p.get("profile", "")).lower() in ("abrupt_p+n", "abrupt"):
            return build_abrupt_junction(
                Na=float(p.get("Na", 1e19)), Nd=float(p.get("Nd", 1e16)),
                Lp_um=float(p.get("Lp_um", 1.0)),
                Ln_um=float(p["Ln_um"]) if "Ln_um" in p else None,
                nx=int(p.get("nx", 200)),
                n_plus=float(p["n_plus"]) if "n_plus" in p else None,
            )
        return build_pn_diode_2d(
            length_um=float(p.get("length_um", 2.0)), height_um=float(p.get("height_um", 0.5)),
            junction_um=float(p.get("junction_um", 1.0)), Na=float(p.get("Na", 1e16)),
            Nd=float(p.get("Nd", 1e16)), nx_half=int(p.get("nx_half", 30)), ny=int(p.get("ny", 5)),
        )
    if device_type == "mosfet":
        return build_mosfet_2d(
            L_gate_um=float(p.get("L_gate_um", 1.0)), L_sd_um=float(p.get("L_sd_um", 0.5)),
            H_si_um=float(p.get("H_si_um", 0.8)), t_ox_nm=float(p.get("t_ox_nm", 15.0)),
            xj_um=float(p.get("xj_um", 0.15)), Na_sub=float(p.get("Na_sub", 1e17)),
            Nd_sd=float(p.get("Nd_sd", 1e19)), workfunction_shift=float(p.get("workfunction_shift", -0.56)),
            nx_sd=int(p.get("nx_sd", 10)), nx_ch=int(p.get("nx_ch", 24)),
            ny_si_surf=int(p.get("ny_si_surf", 14)), ny_si_bulk=int(p.get("ny_si_bulk", 8)),
            ny_ox=int(p.get("ny_ox", 4)),
        )
    raise ValueError(f"breakdown decks support pn_diode and mosfet (got {device_type!r}); "
                     "GaN HEMT BV is available through the Python API after the GaN merge")


def _structure_params(device_type: str, sdeck: Any) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if device_type == "pn_diode":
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
    elif device_type == "mosfet":
        for reg in sdeck.regions:
            if str(reg.get("material", "")).lower() == "sio2" and "thickness_nm" in reg:
                params["t_ox_nm"] = float(reg["thickness_nm"])
            if "L_gate_um" in reg:
                params["L_gate_um"] = float(reg["L_gate_um"])
        for prof in sdeck.profiles:
            sp = str(prof.get("species", "")).lower()
            if sp == "acceptor":
                params["Na_sub"] = float(prof.get("conc", 1e17))
            elif sp == "donor":
                params["Nd_sd"] = float(prof.get("conc", 1e19))
    return params


def run_breakdown_deck(deck_path: str | Path, output_root: str | Path = "results") -> dict[str, Any]:
    deck_path = Path(deck_path)
    text = deck_path.read_text(encoding="utf-8")
    stripped, bd_steps = extract_breakdown_steps(substitute_params(text))
    ddeck = parse_device_deck(stripped)
    device_type = str(ddeck.workspace.get("device_type", "pn_diode"))
    dev_p: dict[str, Any] = {}
    if "structure" in ddeck.workspace:
        sp = (deck_path.parent / str(ddeck.workspace["structure"])).resolve()
        if sp.exists():
            dev_p.update(_structure_params(device_type, parse_structure_deck(sp.read_text(encoding="utf-8"))))
    for k, v in ddeck.workspace.items():
        if k not in ("name", "device_type", "structure", "output_dir"):
            dev_p[k] = v
    models = dict(ddeck.models)
    mesh = _mesh_for(device_type, dev_p)
    mat = MaterialParams(T=float(models.get("T", 300.0)))
    cfg = SolverConfig(
        mobility_model=str(models.get("mobility_model", "caughey_thomas")),
        enable_srh=bool(models.get("enable_srh", True)),
        enable_auger=bool(models.get("enable_auger", False)),
        max_newton_iter=int(ddeck.numerics.get("max_newton_iter", 80)),
    )
    solver = DeviceSolver2D(mesh, mat, cfg)
    solver.solve_equilibrium()

    fixed = {k: float(v.get("bias", 0.0)) for k, v in ddeck.terminals.items()}
    for st in ddeck.sequence:
        if st["op"] == "Bias":
            fixed[str(st["terminal"])] = float(st.get("value", 0.0))
    if not bd_steps:
        # fall back to the last Ramp as the breakdown sweep
        for st in ddeck.sequence:
            if st["op"] == "Ramp":
                bd_steps.append({"terminal": st["terminal"], "start": st["start"], "stop": st["stop"]})
    if not bd_steps:
        raise ValueError("no Breakdown or Ramp statement found")
    spec = bd_steps[-1]
    terminal = str(spec.get("terminal", "drain" if device_type == "mosfet" else "anode"))
    fixed.pop(terminal, None)
    # ramp fixed biases first
    for name, target in fixed.items():
        if abs(target) > 1e-12:
            for vv in np.linspace(0.0, target, max(2, int(abs(target) / 0.25) + 1))[1:]:
                solver.solve_bias({name: float(vv)})

    aval = str(models.get("avalanche_model", "van_overstraeten"))
    material = str(models.get("avalanche_material", "Si"))
    method = str(spec.get("method", "voltage")).lower()
    start = float(spec.get("start", 0.0))
    stop = float(spec.get("stop"))
    compliance = spec.get("compliance", 1e-4)
    compliance = None if compliance in (None, "none") else float(compliance)
    model = None if aval.lower() in ("none", "off") else aval
    drive = str(models.get("avalanche_driving_force", "grad_quasi_fermi"))
    if model is not None:
        from simtcad.device.impact import ImpactIonizationModel
        model = ImpactIonizationModel(name=aval, material=material, T=mat.T, driving_force=drive)

    out: dict[str, Any] = {"deck": str(deck_path), "device_type": device_type, "terminal": terminal,
                           "avalanche_model": aval, "method": method}
    if method == "ionization_integral":
        ii = ionization_integral_bv(solver, terminal, stop, fixed_biases=fixed,
                                    model=aval if model else "van_overstraeten", material=material, start=start)
        out.update(bv=ii["bv"], voltage=[float(v) for v in ii["voltage"]],
                   ionization_integral=[float(v) for v in ii["integral"]], current=[])
    elif method == "resistor":
        r = resistor_sweep(solver, terminal, stop, float(spec.get("resistance", 1e6)), fixed_biases=fixed,
                           steps=int(spec.get("steps", 60)), model=model, material=material, compliance=compliance)
        out.update(bv=r.bv, bv_criterion=r.bv_criterion, stopped_by=r.stopped_by,
                   voltage=r.voltage, current=r.current, applied=r.applied)
    elif method in ("curve", "post_breakdown", "arclength", "arc_length"):
        r = breakdown_curve(solver, terminal, stop, fixed_biases=fixed,
                            compliance=compliance, model=model, material=material)
        out.update(bv=r.bv, bv_criterion=r.bv_criterion, stopped_by=r.stopped_by,
                   voltage=r.voltage, current=r.current)
    else:
        r = breakdown_sweep(solver, terminal, stop, fixed_biases=fixed, start=start,
                            compliance=compliance, model=model, material=material)
        out.update(bv=r.bv, bv_criterion=r.bv_criterion, stopped_by=r.stopped_by,
                   voltage=r.voltage, current=r.current)

    name = str(ddeck.workspace.get("name", deck_path.stem))
    od = Path(output_root) / name
    od.mkdir(parents=True, exist_ok=True)
    with (od / "bv_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if out["current"]:
            w.writerow([f"V_{terminal}", f"I_{terminal}_A_per_cm"])
            for v, i in zip(out["voltage"], out["current"]):
                w.writerow([f"{v:.6g}", f"{i:.6e}"])
        else:
            w.writerow(["V", "ionization_integral"])
            for v, i in zip(out["voltage"], out["ionization_integral"]):
                w.writerow([f"{v:.6g}", f"{i:.6e}"])
    (od / "bv_summary.json").write_text(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)},
                                                 indent=2, ensure_ascii=False), encoding="utf-8")
    out["output_dir"] = str(od)
    return out


# ---------------------------------------------------------------------------
# Minimal clean-room reader for the triage fixture (existing commercial TCAD deck syntax)
# ---------------------------------------------------------------------------

def device_bv_to_otd(cmd_path: str | Path, structure_path: str | Path | None = None) -> str:
    """Translate a breakdown command file (electrodes, avalanche flag, drain goal) into an .otd.

    Only the information needed for a template conversion is read: electrode
    names, the presence of an avalanche keyword, and quasistationary goals.
    """
    text = Path(cmd_path).read_text(encoding="utf-8")
    text_nc = re.sub(r"[#$].*", "", text)
    electrodes = re.findall(r'Name\s*=\s*"(\w+)"\s+Voltage\s*=\s*([-+0-9.eE]+)', text_nc)
    goals = re.findall(r'Goal\s*\{\s*Name\s*=\s*"(\w+)"\s+Voltage\s*=\s*([-+0-9.eE]+)\s*\}', text_nc)
    avalanche = bool(re.search(r"Avalanche", text_nc))
    names = [e[0].lower() for e in electrodes]
    is_mos = "gate" in names and "drain" in names
    lg, tox = 1.0, 15.0
    if structure_path is not None:
        st = Path(structure_path).read_text(encoding="utf-8")
        m = re.search(r"define\s+Lg\s+([0-9.eE+-]+)", st)
        if m:
            lg = float(m.group(1))
        m = re.search(r"define\s+tox\s+([0-9.eE+-]+)", st)
        if m:
            tox = float(m.group(1)) * (1e3 if float(m.group(1)) < 1.0 else 1.0)
    final: dict[str, float] = {n.lower(): float(v) for n, v in electrodes}
    for n, v in goals:
        final[n.lower()] = float(v)
    # the breakdown sweep is the goal with the largest |voltage| (the fixture first
    # ramps the drain to 60 V and then sets the gate to 0 V)
    sweep = max(goals, key=lambda g: abs(float(g[1])))[0].lower() if goals else ("drain" if is_mos else "anode")
    stop = final.get(sweep, 0.0)
    if is_mos:
        lines = [
            "# SimTCAD Device Deck (.otd) converted from a breakdown command file",
            f"# source: {Path(cmd_path).name}",
            "Workspace {",
            '    name = "mos_bv"',
            '    device_type = "mosfet"',
            '    structure = "mosfet_2d.ots"',
            f"    L_gate_um = {lg}",
            f"    t_ox_nm = {tox}",
            "    workfunction_shift = -0.56",
            "}",
            "Terminal {",
        ]
        for t in ("source", "drain", "gate", "bulk"):
            val = 0.0 if t == sweep else final.get(t, 0.0)
            if t == "gate":
                val = 0.0
            lines.append(f"    {t} {{ bias = {val} }}")
        lines += [
            "}",
            "Models {",
            '    mobility_model = "canali"',
            "    enable_srh = true",
            "    enable_auger = true",
            f'    avalanche_model = "{"van_overstraeten" if avalanche else "none"}"',
            "}",
            "Sequence {",
            "    Equilibrium { Poisson }",
            f'    Breakdown(terminal="{sweep}", start=0.0, stop={stop}, compliance=1.0e-4, method="voltage") {{',
            "        Coupled { Poisson Electron Hole }",
            "    }",
            "}",
        ]
        return "\n".join(lines) + "\n"
    raise ValueError("only MOSFET breakdown fixtures are converted by this helper")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run an SimTCAD breakdown deck")
    ap.add_argument("deck", nargs="?")
    ap.add_argument("--device-deck", default=None, help="breakdown command file to convert")
    ap.add_argument("--structure", default=None)
    ap.add_argument("-o", "--output", default="results")
    a = ap.parse_args(argv)
    deck = a.deck
    if a.device_deck:
        otd = device_bv_to_otd(a.device_deck, a.structure)
        out = Path(a.output)
        out.mkdir(parents=True, exist_ok=True)
        deck = out / "mos_bv_converted.otd"
        Path(deck).write_text(otd, encoding="utf-8")
        src_ots = Path(__file__).resolve().parents[3] / "decks" / "mosfet_2d.ots"
        if src_ots.exists():
            (out / "mosfet_2d.ots").write_text(src_ots.read_text(encoding="utf-8"), encoding="utf-8")
    res = run_breakdown_deck(deck, a.output)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
