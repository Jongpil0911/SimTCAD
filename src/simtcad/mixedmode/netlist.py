"""SPICE-like netlist parser and runner for mixed-mode TCAD-circuit simulations.

Supported element cards:
  R<name> <n+> <n-> <val>
  C<name> <n+> <n-> <val> [ic=<v>]
  L<name> <n+> <n-> <val> [r=<r_series>] [ic=<i>]
  V<name> <n+> <n-> <val | DC val | PULSE(v1 v2 td tr tf pw [per]) | PWL(t1 v1 ...) | SIN(vo va freq [td [theta [phi]]])>
  I<name> <n+> <n-> <same waveforms>
  D<name> <na> <nc> [is=<val>] [n=<val>] [cj=<val>]
  X<name> <contact=node ...> type=<pn_diode|nmos|mosfet|pmos> [width_um=<val>] [L_gate_um=<val>] ...

Supported analysis directives:
  .ic v(<node>)=<val>
  .op
  .dc <src> <start> <stop> <step>
  .tran <dt> <t_end> [method=bdf1|bdf2|trapezoidal] [adaptive=true|false]
  .end
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import numpy as np

from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_mosfet_2d, build_pmos_2d, build_pn_diode_2d
from simtcad.mixedmode.circuit import Circuit, MixedModeConfig
from simtcad.mixedmode.waveforms import (
    CircuitWaveform,
    DCWaveform,
    PulseWaveform,
    PWLWaveform,
    SinWaveform,
)

_SUFFIXES: dict[str, float] = {
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "meg": 1e6,
    "g": 1e9,
    "t": 1e12,
}

_NUM_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(meg|[fpnumkgt])?$", re.IGNORECASE)


def parse_eng(token: str) -> float:
    """Parse a SPICE number with optional engineering suffix (e.g. 10k, 1.5u, 20p, 1meg)."""
    s = token.strip().rstrip(",")
    m = _NUM_RE.match(s)
    if not m:
        raise ValueError(f"Cannot parse SPICE numeric value: {token!r}")
    val = float(m.group(1))
    suf = m.group(2)
    if suf:
        val *= _SUFFIXES[suf.lower()]
    return val


def _parse_waveform(rest: str) -> CircuitWaveform:
    s = rest.strip()
    up = s.upper()
    if up.startswith("PULSE"):
        inner = s[s.find("(") + 1 : s.rfind(")")]
        nums = [parse_eng(tok) for tok in inner.replace(",", " ").split()]
        if len(nums) < 6:
            raise ValueError(f"PULSE requires at least 6 args (v1 v2 td tr tf pw [per]): {rest!r}")
        per = nums[6] if len(nums) >= 7 else 0.0
        return PulseWaveform(nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], per)
    if up.startswith("PWL"):
        inner = s[s.find("(") + 1 : s.rfind(")")]
        nums = [parse_eng(tok) for tok in inner.replace(",", " ").split()]
        if len(nums) < 2 or len(nums) % 2 != 0:
            raise ValueError(f"PWL requires pairs of (time, value): {rest!r}")
        pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]
        return PWLWaveform(pts)
    if up.startswith("SIN"):
        inner = s[s.find("(") + 1 : s.rfind(")")]
        nums = [parse_eng(tok) for tok in inner.replace(",", " ").split()]
        if len(nums) < 3:
            raise ValueError(f"SIN requires at least 3 args (vo va freq): {rest!r}")
        td = nums[3] if len(nums) >= 4 else 0.0
        theta = nums[4] if len(nums) >= 5 else 0.0
        phi = nums[5] if len(nums) >= 6 else 0.0
        return SinWaveform(nums[0], nums[1], nums[2], td=td, theta=theta, phi_deg=phi)
    toks = s.split()
    if len(toks) >= 2 and toks[0].upper() == "DC":
        return DCWaveform(parse_eng(toks[1]))
    return DCWaveform(parse_eng(toks[0]))


def _build_tcad_device_from_params(dev_type: str, params: dict[str, str]) -> tuple[DeviceSolver2D, float | None]:
    dtype = dev_type.lower().strip()
    width_um = parse_eng(params["width_um"]) if "width_um" in params else None
    mob = params.get("mobility", "caughey_thomas")
    srh = params.get("srh", "true").lower() in ("true", "1", "yes")
    cfg = SolverConfig(mobility_model=mob, enable_srh=srh, enable_auger=False)

    if dtype in ("pn_diode", "diode"):
        mesh = build_pn_diode_2d(
            length_um=parse_eng(params.get("length_um", "2.0")),
            height_um=parse_eng(params.get("height_um", "0.5")),
            junction_um=parse_eng(params.get("junction_um", "1.0")),
            Na=parse_eng(params.get("Na", "1e16")),
            Nd=parse_eng(params.get("Nd", "1e16")),
            nx_half=int(parse_eng(params.get("nx_half", "25"))),
            ny=int(parse_eng(params.get("ny", "3"))),
            width_cm=parse_eng(params.get("width_cm", "1.0")),
        )
        return DeviceSolver2D(mesh, config=cfg), width_um

    if dtype in ("nmos", "mosfet"):
        mesh = build_mosfet_2d(
            L_gate_um=parse_eng(params.get("L_gate_um", "1.0")),
            t_ox_nm=parse_eng(params.get("t_ox_nm", "15.0")),
            Na_sub=parse_eng(params.get("Na_sub", "1e17")),
            Nd_sd=parse_eng(params.get("Nd_sd", "1e20")),
            workfunction_shift=parse_eng(params.get("workfunction_shift", "-0.56")),
            nx_ch=int(parse_eng(params.get("nx_ch", "20"))),
            width_cm=1.0,
        )
        return DeviceSolver2D(mesh, config=cfg), width_um

    if dtype == "pmos":
        mesh = build_pmos_2d(
            L_gate_um=parse_eng(params.get("L_gate_um", "1.0")),
            t_ox_nm=parse_eng(params.get("t_ox_nm", "15.0")),
            Nd_sub=parse_eng(params.get("Nd_sub", "1e17")),
            Na_sd=parse_eng(params.get("Na_sd", "1e20")),
            workfunction_shift=parse_eng(params.get("workfunction_shift", "0.56")),
            nx_ch=int(parse_eng(params.get("nx_ch", "20"))),
            width_cm=1.0,
        )
        return DeviceSolver2D(mesh, config=cfg), width_um

    raise ValueError(f"Unknown TCAD device type in netlist: {dev_type!r}")


@dataclass
class ParsedNetlist:
    """Parsed mixed-mode netlist with circuit and analysis directives."""

    title: str
    circuit: Circuit
    analyses: list[dict[str, Any]] = field(default_factory=list)


def parse_netlist(text: str) -> ParsedNetlist:
    """Parse a SPICE-like mixed-mode netlist string into a ParsedNetlist."""
    raw_lines = text.splitlines()
    title = "mixedmode"
    analyses: list[dict[str, Any]] = []
    ckt = Circuit(name=title)

    # Strip comments and join continuation lines starting with '+'
    logical_lines: list[str] = []
    for idx, raw in enumerate(raw_lines):
        line = raw.strip()
        if idx == 0:
            # SPICE convention: the first line is always the title.
            title = line.lstrip("*").strip() or title
            ckt.name = title
            continue
        if not line or line.startswith(("*", ";", "#")):
            continue
        # Remove inline ';' or '#' comments
        for cch in (";", "#"):
            if cch in line:
                line = line[: line.index(cch)].strip()
        if not line:
            continue
        if line.startswith("+") and logical_lines:
            logical_lines[-1] = logical_lines[-1] + " " + line[1:].strip()
        else:
            logical_lines.append(line)

    for line in logical_lines:
        low = line.lower()
        if low.startswith(".end"):
            break
        if low.startswith(".title "):
            title = line[7:].strip()
            ckt.name = title
            continue
        if low.startswith(".ic "):
            for tok in line.split()[1:]:
                m = re.match(r"v\(([^)]+)\)\s*=\s*(.+)", tok, re.IGNORECASE)
                if m:
                    ckt.set_ic(m.group(1), parse_eng(m.group(2)))
            continue
        if low == ".op" or low.startswith(".op "):
            analyses.append({"kind": "op"})
            continue
        if low.startswith(".dc "):
            toks = line.split()
            if len(toks) < 5:
                raise ValueError(f"Invalid .dc directive: {line!r}")
            analyses.append({
                "kind": "dc",
                "source": toks[1],
                "start": parse_eng(toks[2]),
                "stop": parse_eng(toks[3]),
                "step": parse_eng(toks[4]),
            })
            continue
        if low.startswith(".tran "):
            toks = line.split()
            if len(toks) < 3:
                raise ValueError(f"Invalid .tran directive: {line!r}")
            entry: dict[str, Any] = {
                "kind": "tran",
                "dt": parse_eng(toks[1]),
                "t_end": parse_eng(toks[2]),
                "method": "bdf2",
                "adaptive": True,
            }
            for kv in toks[3:]:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    kl = k.lower()
                    if kl == "method":
                        entry["method"] = v.lower()
                    elif kl == "adaptive":
                        entry["adaptive"] = v.lower() in ("true", "1", "yes")
            analyses.append(entry)
            continue

        toks = line.split()
        card = toks[0]
        kind = card[0].upper()

        if kind == "R":
            ckt.add_resistor(card, toks[1], toks[2], parse_eng(toks[3]))
        elif kind == "C":
            ic_val = None
            for kv in toks[4:]:
                if kv.lower().startswith("ic="):
                    ic_val = parse_eng(kv.split("=", 1)[1])
            ckt.add_capacitor(card, toks[1], toks[2], parse_eng(toks[3]), ic=ic_val)
        elif kind == "L":
            r_ser = 0.0
            ic_val = None
            for kv in toks[4:]:
                kl = kv.lower()
                if kl.startswith("r="):
                    r_ser = parse_eng(kv.split("=", 1)[1])
                elif kl.startswith("ic="):
                    ic_val = parse_eng(kv.split("=", 1)[1])
            ckt.add_inductor(card, toks[1], toks[2], parse_eng(toks[3]), r_series=r_ser, ic=ic_val)
        elif kind == "V":
            # Split off first 3 tokens preserving parenthesized waveform
            m = re.match(r"^\S+\s+\S+\s+\S+\s+(.+)$", line)
            if not m:
                raise ValueError(f"Invalid V source card: {line!r}")
            ckt.add_vsource(card, toks[1], toks[2], _parse_waveform(m.group(1)))
        elif kind == "I":
            m = re.match(r"^\S+\s+\S+\s+\S+\s+(.+)$", line)
            if not m:
                raise ValueError(f"Invalid I source card: {line!r}")
            ckt.add_isource(card, toks[1], toks[2], _parse_waveform(m.group(1)))
        elif kind == "D":
            kw: dict[str, float] = {}
            for kv in toks[3:]:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    kl = k.lower()
                    if kl == "is":
                        kw["i_s"] = parse_eng(v)
                    elif kl == "n":
                        kw["n_ideal"] = parse_eng(v)
                    elif kl == "cj":
                        kw["c_j"] = parse_eng(v)
            ckt.add_diode(card, toks[1], toks[2], **kw)
        elif kind == "X":
            # X<name> contact=node ... type=<dev_type> [param=val ...]
            kv_all: dict[str, str] = {}
            for tok in toks[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv_all[k.strip()] = v.strip()
            if "type" not in kv_all:
                raise ValueError(f"TCAD element {card} requires type=<pn_diode|nmos|pmos>")
            dev_type = kv_all.pop("type")
            solver, width_um = _build_tcad_device_from_params(dev_type, kv_all)
            contact_names = set(solver.mesh.contacts.keys())
            node_map = {k: v for k, v in kv_all.items() if k in contact_names}
            ckt.add_device(card, solver, node_map, width_um=width_um)
        else:
            raise ValueError(f"Unrecognized netlist card: {line!r}")

    if not analyses:
        analyses.append({"kind": "op"})

    return ParsedNetlist(title=title, circuit=ckt, analyses=analyses)


def parse_netlist_file(path: str | Path) -> ParsedNetlist:
    """Read and parse a mixed-mode netlist file."""
    p = Path(path)
    return parse_netlist(p.read_text(encoding="utf-8"))
