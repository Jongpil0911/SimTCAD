"""SimTCAD Process Deck (.otp) parser/runner and clean-room process deck-subset runner.

Native SimTCAD Process Deck (.otp) follows the same sequential command style as .ots:
  grid dim=1 depth_um=1.0 nz=201
  init species="Boron" conc=1.0e16
  oxidize temp_c=950 time_min=20 ambient="dry"
  deposit material="PolySi" thickness_nm=150
  mask blocked=(0.5, 1.5)
  implant species="Arsenic" dose=5e15 energy_kev=40 model="pearson4"
  diffuse temp_c=1000 time_s=30 ambient="inert"
  extract name="sd_profile" x_um=0.2
  export_device workfunction_shift=-0.35

Also includes a clean-room parser/runner for standard line/region/init/deposit/implant/diffuse/struct
process command files (e.g. the nmos_process/nmos_fps.cmd triage fixture) so they execute
natively in SimTCAD without any commercial license."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any
import numpy as np

from simtcad.deck.parser import DeckParseError, _Cursor, substitute_params, tokenize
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
    export_to_device_mesh,
)
from simtcad.geom.mesh2d import Mesh2D, graded_1d

_VALID_PROCESS_CMDS = {
    "grid",
    "init",
    "oxidize",
    "oxide",
    "deposit",
    "etch",
    "mask",
    "implant",
    "diffuse",
    "anneal",
    "extract",
    "export_device",
}


@dataclass
class ProcessDeck:
    """Parsed native SimTCAD Process Deck (.otp)."""

    commands: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


@dataclass
class ProcessRunOutput:
    """Result of executing a process deck (.otp or process deck-subset)."""

    dimension: int
    state_1d: ProcessState1D | None = None
    state_2d: ProcessState2D | None = None
    extracted: dict[str, Any] = field(default_factory=dict)
    device_mesh: Mesh2D | None = None
    warnings: list[str] = field(default_factory=list)


def parse_process_deck(text: str, params: dict[str, Any] | None = None) -> ProcessDeck:
    """Parse an SimTCAD Process Deck (.otp) string into a ProcessDeck."""
    expanded = substitute_params(text, params)
    tokens = tokenize(expanded)
    cur = _Cursor(tokens)
    pdeck = ProcessDeck()

    while cur.peek().kind != "EOF":
        cmd = cur.expect("IDENT")
        if cmd.value not in _VALID_PROCESS_CMDS:
            raise DeckParseError(
                f"Unknown process command {cmd.value!r}. Valid commands: {sorted(_VALID_PROCESS_CMDS)}",
                cmd.line,
                cmd.col,
            )
        entry: dict[str, Any] = {}
        if cur.peek(skip_newlines=False).kind == "STRING":
            entry["name"] = cur.next(skip_newlines=False).value
        while cur.peek(skip_newlines=False).kind not in ("NEWLINE", "EOF"):
            key_tok = cur.expect("IDENT", skip_newlines=False)
            cur.expect("EQUALS", skip_newlines=False)
            entry[key_tok.value] = cur.parse_value()
        pdeck.commands.append((cmd.value, entry))
    return pdeck


def _as_intervals(val: Any) -> list[tuple[float, float]] | None:
    if val is None or val is False:
        return None
    if isinstance(val, tuple) and len(val) == 2 and all(isinstance(v, (int, float)) for v in val):
        return [(float(val[0]), float(val[1]))]
    if isinstance(val, (list, tuple)) and len(val) % 2 == 0:
        return [(float(val[i]), float(val[i + 1])) for i in range(0, len(val), 2)]
    raise ValueError(f"Expected interval tuple (x0, x1), got {val!r}")


def run_process_deck(text: str, params: dict[str, Any] | None = None) -> ProcessRunOutput:
    """Parse and execute a native SimTCAD Process Deck (.otp)."""
    pdeck = parse_process_deck(text, params=params)
    dim = 1
    width_um = 2.0
    depth_um = 1.0
    nx = 81
    nz = 201

    state1d: ProcessState1D | None = None
    state2d: ProcessState2D | None = None
    extracted: dict[str, Any] = {}
    device_mesh: Mesh2D | None = None

    def _ensure_state() -> None:
        nonlocal state1d, state2d
        if dim == 1 and state1d is None:
            z = graded_1d(0.0, depth_um, nz, bias=1.8)
            state1d = ProcessState1D(z_um=z, doping_cm3=np.zeros_like(z))
        elif dim == 2 and state2d is None:
            state2d = ProcessState2D.uniform(width_um=width_um, depth_um=depth_um, nx=nx, nz=nz, substrate_conc_cm3=0.0)

    for cmd, kw in pdeck.commands:
        if cmd == "grid":
            dim = int(kw.get("dim", 1))
            width_um = float(kw.get("width_um", width_um))
            depth_um = float(kw.get("depth_um", depth_um))
            nx = int(kw.get("nx", nx))
            nz = int(kw.get("nz", 81 if dim == 2 else 201))
        elif cmd == "init":
            sp = normalize_species(str(kw.get("species", "Boron")))
            conc = float(kw.get("conc", kw.get("concentration", 1.0e16)))
            if dim == 1:
                z = graded_1d(0.0, depth_um, nz, bias=float(kw.get("bias", 1.8)))
                state1d = ProcessState1D(
                    z_um=z,
                    doping_cm3=np.zeros_like(z),
                    species_cm3={sp: np.full_like(z, conc)},
                    orientation=str(kw.get("orientation", "100")),
                )
            else:
                state2d = ProcessState2D.uniform(
                    width_um=width_um,
                    depth_um=depth_um,
                    nx=nx,
                    nz=nz,
                    substrate_species=sp,
                    substrate_conc_cm3=conc,
                )
        elif cmd in ("oxidize", "oxide"):
            _ensure_state()
            temp_c = float(kw.get("temp_c", kw.get("temperature_c", 950.0)))
            time_min = float(kw.get("time_min", 20.0))
            ambient = str(kw.get("ambient", "dry"))
            use_massoud = bool(kw.get("massoud", True))
            if dim == 1:
                assert state1d is not None
                OxidationStep(
                    temperature_c=temp_c,
                    time_min=time_min,
                    ambient=ambient,
                    use_massoud=use_massoud,
                    couple_diffusion=bool(kw.get("couple_diffusion", False)),
                ).run(state1d)
            else:
                assert state2d is not None
                OxidationStep2D(
                    temperature_c=temp_c,
                    time_min=time_min,
                    ambient=ambient,
                    use_massoud=use_massoud,
                ).run(state2d)
        elif cmd == "deposit":
            _ensure_state()
            mat = str(kw.get("material", "SiO2"))
            thk_nm = float(kw.get("thickness_nm", float(kw.get("thickness_um", 0.01)) * 1e3))
            mode = str(kw.get("mode", "isotropic"))
            if dim == 1:
                assert state1d is not None
                DepositStep(material=mat, thickness_nm=thk_nm, mode=mode).run(state1d)
            else:
                assert state2d is not None
                DepositStep2D(
                    material=mat,
                    thickness_nm=thk_nm,
                    x_intervals_um=_as_intervals(kw.get("box", kw.get("intervals"))),
                    mode=mode,
                ).run(state2d)
        elif cmd == "etch":
            _ensure_state()
            mat = str(kw.get("material", "SiO2"))
            depth_nm = float(kw.get("depth_nm", float(kw.get("thickness_nm", 20.0))))
            mode = str(kw.get("mode", "anisotropic"))
            if dim == 1:
                assert state1d is not None
                EtchStep(material=mat, depth_nm=depth_nm, mode=mode).run(state1d)
            else:
                assert state2d is not None
                EtchStep2D(
                    material=mat,
                    depth_nm=depth_nm,
                    mode=mode,
                    keep_intervals_um=_as_intervals(kw.get("keep")),
                ).run(state2d)
        elif cmd == "mask":
            _ensure_state()
            if dim == 2:
                assert state2d is not None
                MaskStep2D(
                    openings_um=_as_intervals(kw.get("open", kw.get("openings"))),
                    blocked_um=_as_intervals(kw.get("blocked")),
                ).run(state2d)
        elif cmd == "implant":
            _ensure_state()
            sp = str(kw.get("species", "Boron"))
            dose = float(kw.get("dose", kw.get("dose_cm2", 1.0e14)))
            energy = kw.get("energy_kev", kw.get("energy"))
            energy_f = None if energy is None else float(energy)
            model = str(kw.get("model", "pearson4"))
            tilt = float(kw.get("tilt_deg", kw.get("tilt", 0.0)))
            if dim == 1:
                assert state1d is not None
                ImplantStep(
                    species=sp,
                    dose_cm2=dose,
                    energy_kev=energy_f,
                    model=model,
                    tilt_deg=tilt,
                ).run(state1d)
            else:
                assert state2d is not None
                ImplantStep2D(
                    species=sp,
                    dose_cm2=dose,
                    energy_kev=30.0 if energy_f is None else energy_f,
                    model=model,
                    tilt_deg=tilt,
                    openings_um=_as_intervals(kw.get("open")),
                ).run(state2d)
        elif cmd in ("diffuse", "anneal"):
            _ensure_state()
            temp_c = float(kw.get("temp_c", kw.get("temperature_c", 1000.0)))
            if "time_s" in kw:
                time_s = float(kw["time_s"])
            elif "time_min" in kw:
                time_s = float(kw["time_min"]) * 60.0
            else:
                time_s = 30.0
            model = str(kw.get("model", "fair"))
            method = str(kw.get("method", "crank_nicolson" if dim == 1 else "bdf1"))
            ambient = str(kw.get("ambient", "inert"))
            ted = float(kw.get("ted_factor", 1.0))
            if dim == 1:
                assert state1d is not None
                AnnealStep(
                    temperature_c=temp_c,
                    time_s=time_s,
                    model=model,
                    method=method,
                    ambient=ambient,
                    ted_factor=ted,
                ).run(state1d)
            else:
                assert state2d is not None
                DiffuseStep2D(
                    temperature_c=temp_c,
                    time_s=time_s,
                    model=model,
                    method=method,
                    ted_factor=ted,
                ).run(state2d)
        elif cmd == "extract":
            _ensure_state()
            label = str(kw.get("name", f"extract_{len(extracted)}"))
            if dim == 1:
                assert state1d is not None
                extracted[label] = state1d.extract_metrics()
            else:
                assert state2d is not None
                x_pos = float(kw.get("x_um", 0.5 * width_um))
                extracted[label] = state2d.slice_1d(x_pos).extract_metrics()
        elif cmd == "export_device":
            _ensure_state()
            if dim == 2 and state2d is not None:
                gate_iv = _as_intervals(kw.get("gate"))
                device_mesh = export_to_device_mesh(
                    state2d,
                    gate_interval_um=gate_iv[0] if gate_iv else None,
                    workfunction_shift=float(kw.get("workfunction_shift", -0.35)),
                )

    return ProcessRunOutput(
        dimension=dim,
        state_1d=state1d,
        state_2d=state2d,
        extracted=extracted,
        device_mesh=device_mesh,
    )


_KV_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\s*=\s*("[^"]*"|\S+)')


def run_process_subset_deck(text: str) -> ProcessRunOutput:
    """Clean-room execution of standard 1D/2D process command files (e.g. nmos_fps.cmd).

    Recognizes common TCAD process verbs:
      line, region, init, mask, photo, deposit, etch, implant, diffuse, struct
    When both ``line x`` and ``line y`` are defined, runs on ``ProcessState2D``
    (x = depth [um], y = lateral [um]) and exposes a center 1D slice in ``state_1d``.
    """
    x_lines: list[tuple[float, float]] = []
    y_lines: list[tuple[float, float]] = []
    warnings: list[str] = []

    state1d: ProcessState1D | None = None
    state2d: ProcessState2D | None = None
    dim = 1
    extracted: dict[str, Any] = {}
    masks: dict[str, list[tuple[float, float]]] = {}

    def _build_grid_1d() -> np.ndarray:
        if len(x_lines) >= 2:
            locs = sorted(p[0] for p in x_lines)
            min_sp = min((p[1] for p in x_lines if p[1] > 0), default=0.01)
            z_min, z_max = locs[0], locs[-1]
            n_pts = max(int(round((z_max - z_min) / min(min_sp * 0.1, 0.005))) + 1, 201)
            return np.linspace(z_min, z_max, min(n_pts, 1001))
        return np.linspace(0.0, 1.0, 201)

    def _init_state(sp: str = "Boron", conc: float = 1.0e15) -> None:
        nonlocal state1d, state2d, dim
        if len(x_lines) >= 2 and len(y_lines) >= 2:
            dim = 2
            z_locs = sorted(p[0] for p in x_lines)
            lat_locs = sorted(p[0] for p in y_lines)
            nx = max(min(int(round((lat_locs[-1] - lat_locs[0]) / 0.05)) + 1, 101), 41)
            nz = max(min(int(round((z_locs[-1] - z_locs[0]) / 0.02)) + 1, 121), 51)
            lat_arr = np.linspace(lat_locs[0], lat_locs[-1], nx)
            z_arr = graded_1d(z_locs[0], z_locs[-1], nz, bias=1.5)
            state2d = ProcessState2D(
                x_um=lat_arr,
                z_um=z_arr,
                species_cm3={sp: np.full((len(z_arr), len(lat_arr)), conc, dtype=float)},
            )
            state1d = state2d.slice_1d(0.5 * (lat_locs[0] + lat_locs[-1]))
        else:
            dim = 1
            z = _build_grid_1d()
            state1d = ProcessState1D(
                z_um=z,
                doping_cm3=np.zeros_like(z),
                species_cm3={sp: np.full_like(z, conc)},
            )

    def _ensure() -> None:
        if state1d is None and state2d is None:
            _init_state()

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0].lower()
        rest = line[len(parts[0]):].strip()
        kv = {m.group(1).lower(): m.group(2).strip('"') for m in _KV_RE.finditer(rest)}
        rest_no_kv = _KV_RE.sub("", rest).strip()
        pos = [t.strip('"') for t in rest_no_kv.split() if t.strip()]

        if cmd == "line":
            axis = pos[0].lower() if pos else "x"
            loc = float(kv.get("location", 0.0))
            sp = float(kv.get("spacing", 0.05))
            if axis == "x":
                x_lines.append((loc, sp))
            elif axis == "y":
                y_lines.append((loc, sp))
        elif cmd == "region":
            continue
        elif cmd == "mask":
            mname = kv.get("name", "default")
            left = float(kv.get("left", 0.0))
            right = float(kv.get("right", 0.0))
            masks[mname] = [(min(left, right), max(left, right))]
        elif cmd == "photo":
            _ensure()
            if dim == 2 and state2d is not None:
                mname = kv.get("mask", "default")
                if mname in masks:
                    MaskStep2D(blocked_um=masks[mname]).run(state2d)
        elif cmd == "init":
            conc = float(kv.get("concentration", kv.get("conc", 1.0e15)))
            field_sp = kv.get("field", "Boron")
            _init_state(normalize_species(field_sp), conc)
        elif cmd == "deposit":
            _ensure()
            mat = kv.get("material", pos[0] if pos else "oxide")
            thk_um = float(kv.get("thickness", 0.01))
            if dim == 2 and state2d is not None:
                DepositStep2D(material=mat, thickness_nm=thk_um * 1e3).run(state2d)
            elif state1d is not None:
                DepositStep(material=mat, thickness_nm=thk_um * 1e3).run(state1d)
        elif cmd == "etch":
            _ensure()
            mat = kv.get("material", pos[0] if pos else "oxide")
            thk_um = float(kv.get("thickness", kv.get("depth", 0.01)))
            if dim == 2 and state2d is not None:
                EtchStep2D(material=mat, depth_nm=thk_um * 1e3).run(state2d)
            elif state1d is not None:
                mode = "isotropic" if "isotropic" in [p.lower() for p in pos] else "anisotropic"
                EtchStep(material=mat, depth_nm=thk_um * 1e3, mode=mode).run(state1d)
        elif cmd == "implant":
            _ensure()
            sp = kv.get("species", pos[0] if pos else "Boron")
            dose = float(kv.get("dose", 1.0e13))
            energy = float(kv.get("energy", 30.0))
            tilt = float(kv.get("tilt", 0.0))
            if dim == 2 and state2d is not None:
                ImplantStep2D(species=sp, dose_cm2=dose, energy_kev=energy, tilt_deg=tilt, model="pearson4").run(state2d)
            elif state1d is not None:
                ImplantStep(species=sp, dose_cm2=dose, energy_kev=energy, tilt_deg=tilt, model="pearson4").run(state1d)
        elif cmd == "diffuse":
            _ensure()
            temp_c = float(kv.get("temperature", kv.get("temp", 1000.0)))
            if "time_s" in kv:
                time_s = float(kv["time_s"])
            else:
                time_s = float(kv.get("time", 10.0)) * 60.0
            pos_low = [p.lower() for p in pos]
            if "o2" in pos_low or "dry" in pos_low:
                amb = "dry"
            elif "h2o" in pos_low or "wet" in pos_low:
                amb = "wet"
            else:
                amb = "inert"
            if dim == 2 and state2d is not None:
                if amb in ("dry", "wet"):
                    OxidationStep2D(temperature_c=temp_c, time_min=time_s / 60.0, ambient=amb).run(state2d)
                DiffuseStep2D(temperature_c=temp_c, time_s=time_s, model="fair").run(state2d)
            elif state1d is not None:
                AnnealStep(temperature_c=temp_c, time_s=time_s, ambient=amb, model="fair").run(state1d)
        elif cmd == "struct":
            tag = kv.get("tdr", kv.get("name", "struct"))
            if dim == 2 and state2d is not None:
                x_mid = 0.5 * (float(state2d.x_um[0]) + float(state2d.x_um[-1]))
                extracted[tag] = state2d.slice_1d(x_mid).extract_metrics()
            elif state1d is not None:
                extracted[tag] = state1d.extract_metrics()
        else:
            warnings.append(f"Ignored unrecognized command: {cmd!r}")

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
