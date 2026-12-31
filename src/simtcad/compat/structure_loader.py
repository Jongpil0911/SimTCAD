"""Clean-room standalone loader for TCAD structure scripts (*_dvs.cmd and .ots).

Translates standard Scheme-style 2D geometry/doping/contact statements
((define ...), (sdegeo:create-rectangle ...), (sdegeo:define-contact-set ...),
(sdedr:define-constant-profile ...)) into SimTCAD Structure2D and Mesh2D
with full Python script reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Mapping

from simtcad.design import Structure2D
from simtcad.geom.mesh2d import Mesh2D
from simtcad.triage.deck_project import substitute

_MAT_MAP: dict[str, str] = {
    "silicon": "Si",
    "si": "Si",
    "oxide": "SiO2",
    "sio2": "SiO2",
    "siliconoxide": "SiO2",
    "nitride": "SiN",
    "sin": "SiN",
    "si3n4": "SiN",
    "gan": "GaN",
    "algan": "AlGaN",
    "aln": "AlN",
    "sic": "SiC",
    "4h-sic": "SiC",
    "polysilicon": "Si",
    "polysi": "Si",
}


@dataclass
class LoadedStructure:
    """Result of loading a standalone TCAD structure script."""

    structure: Structure2D
    mesh: Mesh2D
    script: str
    defines: dict[str, float] = field(default_factory=dict)
    contact_names: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _eval_num(expr: str, defs: Mapping[str, float]) -> float:
    tok = expr.strip()
    if tok in defs:
        return defs[tok]
    try:
        return float(tok)
    except ValueError:
        pass
    m = re.match(r"^\(\s*([+\-*/])\s+(\S+)\s+(\S+)\s*\)$", tok)
    if m:
        op, a_s, b_s = m.group(1), m.group(2), m.group(3)
        a, b = _eval_num(a_s, defs), _eval_num(b_s, defs)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/" and b != 0:
            return a / b
    raise ValueError(f"Cannot evaluate numeric expression: {expr!r}")


def load_sde_structure(
    text: str,
    name: str = "structure",
    params: Mapping[str, Any] | None = None,
) -> LoadedStructure:
    """Parse a Scheme-style structure deck (*_dvs.cmd) into Structure2D and Mesh2D."""
    p_map = {str(k): str(v) for k, v in (params or {}).items()}
    sub_text, unresolved = substitute(text, p_map, node=0)
    notes: list[str] = []
    if unresolved:
        notes.append(f"Unresolved @param@ tokens replaced with 1.0: {unresolved}")
        for u in unresolved:
            sub_text = sub_text.replace(f"@{u}@", "1.0")

    clean_lines = [ln.split(";", 1)[0].strip() for ln in sub_text.splitlines()]
    body = "\n".join(ln for ln in clean_lines if ln)

    defs: dict[str, float] = {}
    for m in re.finditer(r"\(define\s+([A-Za-z_][\w.-]*)\s+([^\)\n]+)\)", body):
        k, val_s = m.group(1), m.group(2).strip()
        try:
            defs[k] = _eval_num(val_s, defs)
        except ValueError:
            pass

    s = Structure2D(name=name, units="um")
    region_handles: dict[str, Any] = {}

    rect_re = re.compile(
        r"\(sdegeo:create-rectangle\s+"
        r"\(position\s+([^\s\)]+)\s+([^\s\)]+)(?:\s+[^\s\)]+)?\)\s+"
        r"\(position\s+([^\s\)]+)\s+([^\s\)]+)(?:\s+[^\s\)]+)?\)\s+"
        r'"([^"]+)"\s+"([^"]+)"\s*\)'
    )
    for m in rect_re.finditer(body):
        x0 = _eval_num(m.group(1), defs)
        y0 = _eval_num(m.group(2), defs)
        x1 = _eval_num(m.group(3), defs)
        y1 = _eval_num(m.group(4), defs)
        raw_mat = m.group(5)
        rname = m.group(6)
        mat = _MAT_MAP.get(raw_mat.strip().lower(), "Si")
        if raw_mat.strip().lower() not in _MAT_MAP:
            notes.append(f"Material {raw_mat!r} mapped to Si")
        reg = s.rect(rname, (min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1)), material=mat)
        region_handles[rname] = reg

    profiles: dict[str, tuple[str, float]] = {}
    prof_re = re.compile(
        r'\(sdedr:define-constant-profile\s+"([^"]+)"\s+"([^"]+)"\s+([^\s\)]+)\s*\)'
    )
    for m in prof_re.finditer(body):
        pname, sp_raw, conc_s = m.group(1), m.group(2), m.group(3)
        sp = "P" if ("phosphor" in sp_raw.lower() or "arsenic" in sp_raw.lower() or "donor" in sp_raw.lower()) else "B"
        try:
            profiles[pname] = (sp, _eval_num(conc_s, defs))
        except ValueError:
            pass

    place_re = re.compile(
        r'\(sdedr:define-constant-profile-region\s+"[^"]+"\s+"([^"]+)"\s+"([^"]+)"\s*\)'
    )
    for m in place_re.finditer(body):
        pname, rname = m.group(1), m.group(2)
        if pname in profiles and rname in region_handles:
            sp, conc = profiles[pname]
            s.dope(region_handles[rname], sp, conc)

    contact_names: list[str] = []
    for m in re.finditer(r'\(sdegeo:define-contact-set\s+"([^"]+)"', body):
        cname = m.group(1)
        if cname not in contact_names:
            contact_names.append(cname)

    if not region_handles:
        raise ValueError("No (sdegeo:create-rectangle ...) regions found in structure file.")

    xmin, xmax, ymin, ymax = s._domain()
    semi_regs = [r for r in region_handles.values() if r.material in ("Si", "GaN", "AlGaN", "SiC", "AlN")]
    semi_ymax = max((r.bounds[3] for r in semi_regs), default=ymax)
    semi_xmin = min((r.bounds[0] for r in semi_regs), default=xmin)
    semi_xmax = max((r.bounds[2] for r in semi_regs), default=xmax)
    dx = max(semi_xmax - semi_xmin, 1e-6)
    for cname in contact_names:
        cl = cname.lower()
        if cl in ("bulk", "substrate", "body", "bottom", "cathode"):
            s.contact(cname, side="bottom")
        elif cl in ("gate", "top", "anode"):
            ox_reg = next((r for r in region_handles.values() if r.material == "SiO2"), None)
            if ox_reg is not None and cl == "gate":
                s.contact(cname, on=ox_reg, kind="gate")
            else:
                s.contact(cname, side="top")
        elif cl == "source":
            s.contact(cname, at=(semi_xmin, semi_ymax, semi_xmin + 0.2 * dx, semi_ymax))
        elif cl == "drain":
            s.contact(cname, at=(semi_xmax - 0.2 * dx, semi_ymax, semi_xmax, semi_ymax))
        else:
            s.contact(cname, side="top")

    h_x = max((xmax - xmin) / 20.0, 1e-3)
    h_y = max((ymax - ymin) / 20.0, 1e-3)
    s.mesh(max_size_x=h_x, max_size_y=h_y)
    mesh = s.build(check=False)
    return LoadedStructure(
        structure=s,
        mesh=mesh,
        script=s.to_script(),
        defines=defs,
        contact_names=contact_names,
        notes=notes,
    )


def load_structure_file(
    path: str | Path,
    params: Mapping[str, Any] | None = None,
) -> LoadedStructure:
    """Load a standalone *_dvs.cmd structure file into Structure2D + Mesh2D."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    return load_sde_structure(text, name=p.stem, params=params)
