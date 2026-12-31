"""Clean-room compatibility parser for line-oriented TCAD device/process decks (.in).

Supports common publicly documented line-oriented TCAD input conventions
(device simulation: mesh/region/electrode/doping/models/contact/solve;
process simulation: line/init/deposit/etch/implant/diffus/extract)
so existing .in decks can run directly on SimTCAD native solvers.

No commercial source code or manual text is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping
import numpy as np

from simtcad.fab.deck import ProcessRunOutput
from simtcad.fab.implant import normalize_species
from simtcad.fab.process import (
    AnnealStep,
    DepositStep,
    DepositStep2D,
    DiffuseStep2D,
    EtchStep,
    EtchStep2D,
    ImplantStep,
    ImplantStep2D,
    MaskStep2D,
    OxidationStep,
    OxidationStep2D,
    ProcessState1D,
    ProcessState2D,
)
from simtcad.geom.mesh2d import graded_1d

_DEVICE_GO_RE = re.compile(r"(?mi)^\s*go\s+atlas\b")
_PROCESS_GO_RE = re.compile(r"(?mi)^\s*go\s+athena\b")
_ATLAS_LINE_RE = re.compile(r"(?mi)^\s*(?:x\.mesh|y\.mesh|electrode|doping|models|contact|solve)\b")
_ATHENA_LINE_RE = re.compile(r"(?mi)^\s*(?:diffus(?:e)?|implant|init\s+silicon|deposit|etch)\b")
_KV_TOKEN_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*("[^"]*"|\S+)')


def detect_in_deck_kind(text: str) -> str:
    """Return 'atlas_in' for device .in decks or 'athena_in' for process .in decks."""
    if _DEVICE_GO_RE.search(text):
        return "atlas_in"
    if _PROCESS_GO_RE.search(text):
        return "athena_in"
    has_atlas = bool(_ATLAS_LINE_RE.search(text))
    has_athena = bool(_ATHENA_LINE_RE.search(text))
    if has_athena and not has_atlas:
        return "athena_in"
    if has_atlas:
        return "atlas_in"
    raise ValueError("Could not classify .in deck as device (atlas_in) or process (athena_in).")


def _preprocess_lines(text: str, extra_params: Mapping[str, Any] | None = None) -> list[str]:
    """Strip # comments, join backslash continuations, and expand set k=v / $k."""
    variables: dict[str, str] = {}
    if extra_params:
        for k, v in extra_params.items():
            variables[str(k)] = str(v)

    logical: list[str] = []
    buf = ""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            if buf:
                logical.append(buf)
                buf = ""
            continue
        if line.endswith("\\"):
            buf = (buf + " " + line[:-1].strip()).strip()
        else:
            full = (buf + " " + line).strip() if buf else line
            logical.append(full)
            buf = ""
    if buf:
        logical.append(buf)

    out: list[str] = []
    for line in logical:
        m = re.match(r"(?i)^set\s+([A-Za-z_]\w*)\s*=\s*(.+)$", line)
        if m:
            k, v = m.group(1), m.group(2).strip().strip('"')
            if k not in variables:
                variables[k] = v
            continue
        expanded = re.sub(
            r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))",
            lambda mm: variables.get(mm.group(1) or mm.group(2), mm.group(0)),
            line,
        )
        out.append(expanded)
    return out


def _parse_stmt(line: str) -> tuple[str, dict[str, str], list[str]]:
    """Split a statement into (command_lower, kv_dict_lower, flag_tokens_lower)."""
    parts = line.split(None, 1)
    cmd = parts[0].lower()
    rest = parts[1] if len(parts) > 1 else ""
    kv: dict[str, str] = {}
    for m in _KV_TOKEN_RE.finditer(rest):
        kv[m.group(1).lower()] = m.group(2).strip('"')
    rem = _KV_TOKEN_RE.sub("", rest)
    flags = [t.strip('"').lower() for t in rem.split() if t.strip()]
    return cmd, kv, flags


def _fval(kv: Mapping[str, str], *keys: str, default: float | None = None) -> float | None:
    for k in keys:
        if k in kv:
            try:
                return float(kv[k])
            except ValueError:
                pass
    return default


@dataclass
class AtlasRegion:
    num: int
    material: str
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None


@dataclass
class AtlasElectrode:
    name: str
    location: str = ""
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None


@dataclass
class AtlasDoping:
    profile: str
    polarity: str
    conc: float
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None


@dataclass
class AtlasSolve:
    is_init: bool = False
    fixed_biases: dict[str, float] = field(default_factory=dict)
    sweep_electrode: str = ""
    v_start: float | None = None
    v_step: float | None = None
    v_final: float | None = None


@dataclass
class AtlasDeck:
    x_mesh: list[tuple[float, float]] = field(default_factory=list)
    y_mesh: list[tuple[float, float]] = field(default_factory=list)
    regions: list[AtlasRegion] = field(default_factory=list)
    electrodes: list[AtlasElectrode] = field(default_factory=list)
    dopings: list[AtlasDoping] = field(default_factory=list)
    models: set[str] = field(default_factory=set)
    temperature_k: float = 300.0
    contacts: dict[str, dict[str, float]] = field(default_factory=dict)
    solves: list[AtlasSolve] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def parse_atlas_deck(text: str, params: Mapping[str, Any] | None = None) -> AtlasDeck:
    """Parse a line-oriented device deck into an AtlasDeck."""
    deck = AtlasDeck()
    for line in _preprocess_lines(text, extra_params=params):
        cmd, kv, flags = _parse_stmt(line)
        if cmd in ("go", "quit", "end", "mesh", "method", "log", "output", "save", "tonyplot", "extract"):
            continue
        if cmd == "x.mesh":
            loc = _fval(kv, "loc", "location", default=0.0)
            spac = _fval(kv, "spac", "spacing", default=0.05)
            deck.x_mesh.append((float(loc or 0.0), float(spac or 0.05)))
        elif cmd == "y.mesh":
            loc = _fval(kv, "loc", "location", default=0.0)
            spac = _fval(kv, "spac", "spacing", default=0.05)
            deck.y_mesh.append((float(loc or 0.0), float(spac or 0.05)))
        elif cmd == "region":
            num = int(_fval(kv, "num", "number", default=float(len(deck.regions) + 1)) or 1)
            mat = kv.get("material", "")
            if not mat:
                for cand in ("silicon", "oxide", "sio2", "nitride", "si3n4", "sic", "gan", "algan", "polysilicon"):
                    if cand in flags:
                        mat = cand
                        break
            deck.regions.append(
                AtlasRegion(
                    num=num,
                    material=mat or "silicon",
                    x_min=_fval(kv, "x.min"),
                    x_max=_fval(kv, "x.max"),
                    y_min=_fval(kv, "y.min"),
                    y_max=_fval(kv, "y.max"),
                )
            )
        elif cmd == "electrode":
            name = kv.get("name", f"elec_{len(deck.electrodes)}")
            loc = next((f for f in ("top", "bottom", "left", "right") if f in flags), "")
            deck.electrodes.append(
                AtlasElectrode(
                    name=name.lower(),
                    location=loc,
                    x_min=_fval(kv, "x.min"),
                    x_max=_fval(kv, "x.max"),
                    y_min=_fval(kv, "y.min"),
                    y_max=_fval(kv, "y.max"),
                )
            )
        elif cmd == "doping":
            prof = "gaussian" if "gaussian" in flags or "gauss" in flags else "uniform"
            pol = "n" if ("n.type" in flags or "donor" in flags) else "p"
            conc = _fval(kv, "conc", "concentration", default=1.0e16)
            deck.dopings.append(
                AtlasDoping(
                    profile=prof,
                    polarity=pol,
                    conc=float(conc or 1.0e16),
                    x_min=_fval(kv, "x.min"),
                    x_max=_fval(kv, "x.max"),
                    y_min=_fval(kv, "y.min"),
                    y_max=_fval(kv, "y.max"),
                )
            )
        elif cmd in ("model", "models"):
            for fl in flags:
                deck.models.add(fl)
            t = _fval(kv, "temp", "temperature")
            if t is not None:
                deck.temperature_k = float(t)
        elif cmd == "contact":
            name = kv.get("name", "gate").lower()
            wf = _fval(kv, "workfun", "workfunction")
            if wf is not None:
                deck.contacts.setdefault(name, {})["workfunction"] = float(wf)
        elif cmd == "solve":
            sv = AtlasSolve(is_init=("init" in flags))
            sweep_name = kv.get("name", "").lower()
            vstep = _fval(kv, "vstep")
            vfinal = _fval(kv, "vfinal")
            for k, v in kv.items():
                if k.startswith("v") and k not in ("vstep", "vfinal"):
                    elec = k[1:]
                    try:
                        val = float(v)
                    except ValueError:
                        continue
                    if sweep_name and elec == sweep_name and vstep is not None and vfinal is not None:
                        sv.sweep_electrode = sweep_name
                        sv.v_start = val
                        sv.v_step = vstep
                        sv.v_final = vfinal
                    else:
                        sv.fixed_biases[elec] = val
            if sweep_name and vstep is not None and vfinal is not None and not sv.sweep_electrode:
                sv.sweep_electrode = sweep_name
                sv.v_start = sv.fixed_biases.pop(sweep_name, 0.0)
                sv.v_step = vstep
                sv.v_final = vfinal
            deck.solves.append(sv)
        else:
            deck.notes.append(f"Ignored statement: {cmd}")
    return deck


def _infer_device_type(deck: AtlasDeck) -> str:
    enames = {e.name for e in deck.electrodes}
    if {"gate", "source", "drain"}.issubset(enames) or "gate" in enames:
        return "mosfet"
    return "pn_diode"


def atlas_to_toml(deck: AtlasDeck, name: str = "atlas_compat") -> tuple[str, dict[str, Any]]:
    """Translate an AtlasDeck into a SimTCAD TOML deck string + metadata dict."""
    dev_type = _infer_device_type(deck)
    notes = list(deck.notes)

    mob = "caughey_thomas"
    if "fldmob" in deck.models or "canali" in deck.models:
        mob = "canali"
    if "cvt" in deck.models or "lombardi" in deck.models:
        mob = "lombardi_caughey_thomas_canali" if ("fldmob" in deck.models or "canali" in deck.models) else "lombardi_caughey_thomas"

    enable_srh = ("srh" in deck.models) or (not deck.models)
    enable_auger = "auger" in deck.models
    use_fermi = "fermi" in deck.models
    use_bgn = "bgn" in deck.models

    fixed: dict[str, float] = {}
    sweep_elec = ""
    v_start = 0.0
    v_stop = 0.7 if dev_type == "pn_diode" else 1.5
    steps = 15
    for sv in deck.solves:
        fixed.update(sv.fixed_biases)
        if sv.sweep_electrode and sv.v_final is not None:
            sweep_elec = sv.sweep_electrode
            v_start = float(sv.v_start if sv.v_start is not None else 0.0)
            v_stop = float(sv.v_final)
            if sv.v_step and abs(sv.v_step) > 0:
                steps = max(int(round(abs(v_stop - v_start) / abs(sv.v_step))) + 1, 2)

    lines: list[str] = [
        "[project]",
        f'name = "{name}"',
        "",
        "[device]",
        f'type = "{dev_type}"',
    ]

    if dev_type == "pn_diode":
        p_dops = [d.conc for d in deck.dopings if d.polarity == "p"]
        n_dops = [d.conc for d in deck.dopings if d.polarity == "n"]
        na = max(p_dops) if p_dops else 1.0e16
        nd = max(n_dops) if n_dops else 1.0e16
        x_locs = [p[0] for p in deck.x_mesh]
        y_locs = [p[0] for p in deck.y_mesh]
        span_x = (max(x_locs) - min(x_locs)) if len(x_locs) >= 2 else 0.0
        span_y = (max(y_locs) - min(y_locs)) if len(y_locs) >= 2 else 0.0
        length_um = max(span_x, span_y) if max(span_x, span_y) > 0 else 2.0
        lines.append(f"Na = {na:.6g}")
        lines.append(f"Nd = {nd:.6g}")
        lines.append(f"length_um = {length_um:.6g}")
        terminal = sweep_elec if sweep_elec in ("anode", "cathode") else "anode"
        if terminal == "cathode":
            v_start, v_stop = -v_start, -v_stop
            terminal = "anode"
        fixed_clean = {k: v for k, v in fixed.items() if k in ("anode", "cathode") and k != terminal}
        current_elec = "anode"
    else:
        p_dops = [d.conc for d in deck.dopings if d.polarity == "p"]
        n_dops = [d.conc for d in deck.dopings if d.polarity == "n"]
        na_sub = min(p_dops) if p_dops else 1.0e17
        nd_sd = max(n_dops) if n_dops else 1.0e19
        gate_e = next((e for e in deck.electrodes if e.name == "gate"), None)
        if gate_e is not None and gate_e.x_min is not None and gate_e.x_max is not None:
            l_gate_um = abs(gate_e.x_max - gate_e.x_min)
        else:
            l_gate_um = 1.0
            notes.append("Gate length inferred as default 1.0 um")
        ox_r = next((r for r in deck.regions if r.material in ("oxide", "sio2")), None)
        if ox_r is not None and ox_r.y_min is not None and ox_r.y_max is not None:
            t_ox_nm = abs(ox_r.y_max - ox_r.y_min) * 1e3
        else:
            t_ox_nm = 15.0
            notes.append("Gate oxide thickness inferred as default 15.0 nm")
        lines.append(f"L_gate_um = {l_gate_um:.6g}")
        lines.append(f"t_ox_nm = {t_ox_nm:.6g}")
        lines.append(f"Na_sub = {na_sub:.6g}")
        lines.append(f"Nd_sd = {nd_sd:.6g}")
        if "gate" in deck.contacts and "workfunction" in deck.contacts["gate"]:
            wf = deck.contacts["gate"]["workfunction"]
            lines.append(f"workfunction_shift = {wf - 4.61:.6g}")
        terminal = sweep_elec if sweep_elec in ("gate", "drain") else "gate"
        fixed_clean = {}
        for k, v in fixed.items():
            kk = "bulk" if k in ("substrate", "body") else k
            if kk in ("source", "drain", "gate", "bulk") and kk != terminal:
                fixed_clean[kk] = v
        current_elec = "drain"

    lines += [
        "",
        "[physics]",
        f'mobility_model = "{mob}"',
        f"enable_srh = {'true' if enable_srh else 'false'}",
        f"enable_auger = {'true' if enable_auger else 'false'}",
        f"T = {deck.temperature_k:.6g}",
    ]
    if use_fermi:
        lines.append('statistics = "fermi"')
    if use_bgn:
        lines.append('bgn_model = "slotboom"')

    lines += [
        "",
        "[solve]",
        f'terminal = "{terminal}"',
        f"start = {v_start:.6g}",
        f"stop = {v_stop:.6g}",
        f"steps = {steps}",
    ]
    if fixed_clean:
        fb_str = ", ".join(f"{k} = {v:.6g}" for k, v in fixed_clean.items())
        lines.append(f"fixed_biases = {{ {fb_str} }}")

    toml_text = "\n".join(lines) + "\n"
    meta = {
        "device_type": dev_type,
        "sweep_terminal": terminal,
        "current_electrode": current_elec,
        "fixed_biases": fixed_clean,
        "notes": notes,
    }
    return toml_text, meta


def run_athena_deck(text: str, params: Mapping[str, Any] | None = None) -> ProcessRunOutput:
    """Clean-room execution of line-oriented 1D/2D process decks (.in)."""
    x_lines: list[tuple[float, float]] = []
    y_lines: list[tuple[float, float]] = []
    warnings: list[str] = []
    extracted: dict[str, Any] = {}

    state1d: ProcessState1D | None = None
    state2d: ProcessState2D | None = None
    dim = 1

    def _init_states(species: str, conc: float) -> None:
        nonlocal state1d, state2d, dim
        if len(x_lines) >= 2 and len(y_lines) >= 2:
            dim = 2
            x_locs = sorted(p[0] for p in x_lines)
            y_locs = sorted(p[0] for p in y_lines)
            nx = max(min(int(round((x_locs[-1] - x_locs[0]) / 0.05)) + 1, 101), 41)
            nz = max(min(int(round((y_locs[-1] - y_locs[0]) / 0.02)) + 1, 121), 51)
            x_arr = np.linspace(x_locs[0], x_locs[-1], nx)
            z_arr = graded_1d(y_locs[0], y_locs[-1], nz, bias=1.5)
            state2d = ProcessState2D(
                x_um=x_arr,
                z_um=z_arr,
                species_cm3={species: np.full((len(z_arr), len(x_arr)), conc, dtype=float)},
            )
            state1d = state2d.slice_1d(0.5 * (x_locs[0] + x_locs[-1]))
        else:
            dim = 1
            locs = sorted(p[0] for p in (y_lines if len(y_lines) >= 2 else x_lines))
            z_min, z_max = (locs[0], locs[-1]) if len(locs) >= 2 else (0.0, 1.0)
            z = np.linspace(z_min, z_max, 201)
            state1d = ProcessState1D(
                z_um=z,
                doping_cm3=np.zeros_like(z),
                species_cm3={species: np.full_like(z, conc)},
            )

    def _ensure() -> None:
        if state1d is None and state2d is None:
            _init_states("Boron", 1.0e15)

    for line in _preprocess_lines(text, extra_params=params):
        cmd, kv, flags = _parse_stmt(line)
        if cmd in ("go", "quit", "end", "method", "tonyplot"):
            continue
        if cmd == "line":
            axis = "y" if "y" in flags else "x"
            loc = float(_fval(kv, "loc", "location", default=0.0) or 0.0)
            spac = float(_fval(kv, "spac", "spacing", default=0.05) or 0.05)
            if axis == "x":
                x_lines.append((loc, spac))
            else:
                y_lines.append((loc, spac))
        elif cmd == "init":
            sp = "Boron"
            conc = 1.0e15
            for key, spec_name in (
                ("c.boron", "Boron"),
                ("c.phos", "Phosphorus"),
                ("c.phosphorus", "Phosphorus"),
                ("c.arsenic", "Arsenic"),
                ("c.antimony", "Arsenic"),
            ):
                if key in kv:
                    sp = spec_name
                    conc = float(kv[key])
                    break
            if "conc" in kv or "concentration" in kv:
                conc = float(_fval(kv, "conc", "concentration", default=conc) or conc)
            _init_states(normalize_species(sp), conc)
        elif cmd == "deposit":
            _ensure()
            mat = next((m for m in ("oxide", "polysilicon", "poly", "nitride", "silicon", "photoresist") if m in flags), kv.get("material", "oxide"))
            thk_um = float(_fval(kv, "thick", "thickness", default=0.01) or 0.01)
            if dim == 2 and state2d is not None:
                DepositStep2D(material=mat, thickness_nm=thk_um * 1e3).run(state2d)
            elif state1d is not None:
                DepositStep(material=mat, thickness_nm=thk_um * 1e3).run(state1d)
        elif cmd == "etch":
            _ensure()
            mat = next((m for m in ("oxide", "polysilicon", "poly", "nitride", "silicon", "photoresist") if m in flags), kv.get("material", "oxide"))
            thk_um = float(_fval(kv, "thick", "thickness", "depth", default=0.01) or 0.01)
            if dim == 2 and state2d is not None:
                x0, x1 = float(state2d.x_um[0]), float(state2d.x_um[-1])
                p1x = _fval(kv, "p1.x")
                p2x = _fval(kv, "p2.x")
                if "left" in flags and p1x is not None:
                    MaskStep2D(openings_um=[(x0, p1x)]).run(state2d)
                elif "right" in flags and p1x is not None:
                    MaskStep2D(openings_um=[(p1x, x1)]).run(state2d)
                elif "start" in flags and p1x is not None and p2x is not None:
                    MaskStep2D(openings_um=[(min(p1x, p2x), max(p1x, p2x))]).run(state2d)
                EtchStep2D(material=mat, depth_nm=thk_um * 1e3).run(state2d)
            elif state1d is not None:
                mode = "isotropic" if "isotropic" in flags else "anisotropic"
                EtchStep(material=mat, depth_nm=thk_um * 1e3, mode=mode).run(state1d)
        elif cmd == "implant":
            _ensure()
            sp_raw = next((s for s in ("boron", "phosphorus", "phos", "arsenic", "bf2") if s in flags), kv.get("species", "boron"))
            sp = normalize_species("Phosphorus" if sp_raw == "phos" else sp_raw)
            dose = float(_fval(kv, "dose", default=1.0e13) or 1.0e13)
            energy = float(_fval(kv, "energy", default=30.0) or 30.0)
            tilt = float(_fval(kv, "tilt", default=0.0) or 0.0)
            if dim == 2 and state2d is not None:
                ImplantStep2D(species=sp, dose_cm2=dose, energy_kev=energy, tilt_deg=tilt, model="pearson4").run(state2d)
            elif state1d is not None:
                ImplantStep(species=sp, dose_cm2=dose, energy_kev=energy, tilt_deg=tilt, model="pearson4").run(state1d)
        elif cmd in ("diffus", "diffuse", "anneal"):
            _ensure()
            temp_c = float(_fval(kv, "temp", "temperature", default=1000.0) or 1000.0)
            time_min = float(_fval(kv, "time", default=10.0) or 10.0)
            if "dryo2" in flags or "dry" in flags or "o2" in flags:
                amb = "dry"
            elif "weto2" in flags or "wet" in flags or "h2o" in flags:
                amb = "wet"
            else:
                amb = "inert"
            if dim == 2 and state2d is not None:
                if amb in ("dry", "wet"):
                    OxidationStep2D(temperature_c=temp_c, time_min=time_min, ambient=amb).run(state2d)
                DiffuseStep2D(temperature_c=temp_c, time_s=time_min * 60.0, model="fair").run(state2d)
            elif state1d is not None:
                if amb in ("dry", "wet"):
                    OxidationStep(temperature_c=temp_c, time_min=time_min, ambient=amb).run(state1d)
                AnnealStep(temperature_c=temp_c, time_s=time_min * 60.0, ambient=amb, model="fair").run(state1d)
        elif cmd in ("extract", "struct", "structure"):
            _ensure()
            tag = kv.get("name", kv.get("outf", f"extract_{len(extracted)}"))
            if dim == 2 and state2d is not None:
                x_mid = 0.5 * (float(state2d.x_um[0]) + float(state2d.x_um[-1]))
                extracted[tag] = state2d.slice_1d(x_mid).extract_metrics()
            elif state1d is not None:
                extracted[tag] = state1d.extract_metrics()
        else:
            warnings.append(f"Ignored unrecognized process statement: {cmd!r}")

    if dim == 2 and state2d is not None:
        state1d = state2d.slice_1d(0.5 * (float(state2d.x_um[0]) + float(state2d.x_um[-1])))
        if "final" not in extracted:
            extracted["final"] = state1d.extract_metrics()
    elif state1d is not None and "final" not in extracted:
        extracted["final"] = state1d.extract_metrics()

    return ProcessRunOutput(
        dimension=dim,
        state_1d=state1d,
        state_2d=state2d,
        extracted=extracted,
        warnings=warnings,
    )
