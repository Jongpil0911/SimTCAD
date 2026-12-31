"""Clean-room feature extractor for existing commercial TCAD device / structure / process input decks.

The parser only recognises the block structure of the input files (section
names, nested braces, ``key = value`` pairs) so that interoperability
classification is possible.  No vendor code or manual text is used.
"""

from __future__ import annotations

from simtcad.triage._deckfmt import DR_PREFIX, GEO_PREFIX, PROCESS_TOOL, STRUCT_3D

from dataclasses import dataclass, field
import re
from typing import Any


# --------------------------------------------------------------------------- #
# Lexing helpers
# --------------------------------------------------------------------------- #

def strip_comments(text: str, scheme: bool = False) -> str:
    """Remove comments while keeping newlines (for line numbers) and strings."""
    out: list[str] = []
    i, n = 0, len(text)
    in_str = False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == '"' and text[i - 1] != "\\":
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if scheme and c == ";":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if not scheme and c == "#" and (i == 0 or text[i - 1] in " \t\n"):
            while i < n and text[i] != "\n":
                i += 1
            continue
        if not scheme and c == "*":
            prev = text[i - 1] if i > 0 else "\n"
            if prev in " \t\n":
                while i < n and text[i] != "\n":
                    i += 1
                continue
        out.append(c)
        i += 1
    return "".join(out)


@dataclass
class Block:
    name: str
    args: str  # text inside the (...) that follows the name, if any
    body: str


def _match(text: str, start: int, open_c: str, close_c: str) -> int:
    depth = 0
    in_str = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return i
    return len(text) - 1


def top_blocks(text: str) -> list[Block]:
    """Split a deck into top-level ``Name(...) { body }`` blocks."""
    blocks: list[Block] = []
    i, n = 0, len(text)
    while i < n:
        m = re.compile(r"([A-Za-z_]\w*)").search(text, i)
        if not m:
            break
        name = m.group(1)
        j = m.end()
        while j < n and text[j] in " \t\r\n":
            j += 1
        args = ""
        if j < n and text[j] == "(":
            k = _match(text, j, "(", ")")
            args = text[j + 1:k]
            j = k + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
        if j < n and text[j] == "{":
            k = _match(text, j, "{", "}")
            blocks.append(Block(name, args, text[j + 1:k]))
            i = k + 1
        else:
            i = m.end()
    return blocks


def sub_items(body: str) -> list[tuple[str, str, str]]:
    """Items inside a block: (name, paren-args, brace-body). Bare words give ('word','','')."""
    items: list[tuple[str, str, str]] = []
    i, n = 0, len(body)
    word = re.compile(r"[A-Za-z_][\w]*")
    while i < n:
        c = body[i]
        if c in " \t\r\n,=":
            i += 1
            continue
        if c == "{":
            k = _match(body, i, "{", "}")
            items.append(("", "", body[i + 1:k]))
            i = k + 1
            continue
        if c == "(":
            k = _match(body, i, "(", ")")
            items.append(("", body[i + 1:k], ""))
            i = k + 1
            continue
        m = word.match(body, i)
        if not m:
            i += 1
            continue
        name = m.group(0)
        j = m.end()
        args = ""
        inner = ""
        k2 = j
        while k2 < n and body[k2] in " \t\r\n":
            k2 += 1
        if k2 < n and body[k2] == "(":
            e = _match(body, k2, "(", ")")
            args = body[k2 + 1:e]
            k2 = e + 1
            while k2 < n and body[k2] in " \t\r\n":
                k2 += 1
        if k2 < n and body[k2] == "{":
            e = _match(body, k2, "{", "}")
            inner = body[k2 + 1:e]
            k2 = e + 1
        if k2 < n and body[k2] == "=" and not args and not inner:
            # key = value : skip the value token
            k3 = k2 + 1
            while k3 < n and body[k3] in " \t":
                k3 += 1
            if k3 < n and body[k3] == '"':
                e = body.find('"', k3 + 1)
                k3 = e + 1 if e >= 0 else n
            else:
                while k3 < n and body[k3] not in " \t\r\n":
                    k3 += 1
            items.append((name, "=VALUE", ""))
            i = k3
            continue
        items.append((name, args, inner))
        i = max(k2, j)
    return items


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_]\w*", text)


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #

@dataclass
class Ramp:
    kind: str  # quasistationary | transient | ac | other
    electrode: str = ""
    goal: float | None = None
    t_final: float | None = None
    initial_step: float | None = None
    max_step: float | None = None
    min_step: float | None = None


@dataclass
class Features:
    tool: str = "device"
    sections: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    electrodes: dict[str, dict[str, str]] = field(default_factory=dict)
    physics: list[str] = field(default_factory=list)  # canonical feature keys
    physics_detail: dict[str, list[str]] = field(default_factory=dict)
    materials: list[str] = field(default_factory=list)
    regions: list[str] = field(default_factory=list)
    equations: list[str] = field(default_factory=list)
    solve_types: list[str] = field(default_factory=list)
    ramps: list[Ramp] = field(default_factory=list)
    dimension: int = 2
    mixed_mode: bool = False
    math: dict[str, str] = field(default_factory=dict)
    temperature: float | None = None
    raw_unknown: list[str] = field(default_factory=list)
    structure: dict[str, Any] = field(default_factory=dict)

    def add(self, key: str, detail: str = "") -> None:
        if key not in self.physics:
            self.physics.append(key)
        if detail:
            self.physics_detail.setdefault(key, [])
            if detail not in self.physics_detail[key]:
                self.physics_detail[key].append(detail)


def _parse_kv_entries(body: str) -> list[dict[str, str]]:
    """Parse ``{ Name="a" Voltage=0 }`` style entries."""
    entries = []
    i = 0
    while True:
        j = body.find("{", i)
        if j < 0:
            break
        k = _match(body, j, "{", "}")
        inner = body[j + 1:k]
        d = {m.group(1).lower(): m.group(2).strip('"') for m in re.finditer(r'(\w+)\s*=\s*("[^"]*"|[^\s}]+)', inner)}
        if not d:
            w = _words(inner)
            if w:
                d = {"name": w[0]}
        if re.search(r"\bSchottky\b", inner, re.I):
            d["schottky"] = "1"
        entries.append(d)
        i = k + 1
    return entries


_MOBILITY_MAP = {
    "dopingdependence": "mobility.doping_dependence",
    "dopingdep": "mobility.doping_dependence",
    "enormal": "mobility.enormal",
    "highfieldsaturation": "mobility.high_field_saturation",
    "highfieldsaturation(gradquasi fermi)": "mobility.high_field_saturation",
    "carrier-carrier-scattering": "mobility.carrier_carrier",
    "phumob": "mobility.phumob",
    "ialmob": "mobility.ialmob",
    "thinlayer": "mobility.thin_layer",
    "balmob": "mobility.balmob",
    "lombardi": "mobility.enormal",
    "masetti": "mobility.doping_dependence",
    "arora": "mobility.doping_dependence",
    "canali": "mobility.high_field_saturation",
}

_RECOMB_MAP = {
    "srh": "recomb.srh",
    "dopingdep": "recomb.srh_doping_dep",
    "tempdep": "recomb.srh_temp_dep",
    "auger": "recomb.auger",
    "avalanche": "recomb.avalanche",
    "band2band": "recomb.band2band",
    "radiative": "recomb.radiative",
    "cdl": "recomb.coupled_defect_level",
    "band2band(ehurkx)": "recomb.band2band",
}


def _physics_block(args: str, body: str, f: Features) -> None:
    scope = ""
    m = re.search(r'(\w+)\s*=\s*"?([\w/]+)"?', args)
    if m:
        scope = m.group(1).lower()
        if scope == "material":
            f.materials.append(m.group(2))
        elif scope == "region":
            f.regions.append(m.group(2))
        elif scope in ("materialinterface", "regioninterface"):
            f.add("interface_physics", m.group(2))
            for part in m.group(2).split("/"):
                if part and part not in f.materials:
                    f.materials.append(part)
    for name, pargs, inner in sub_items(body):
        low = name.lower()
        if not low:
            continue
        if low == "mobility":
            subs = sub_items(inner) if inner else []
            if not subs and not pargs:
                f.add("mobility.constant")
            for sname, sargs, sinner in subs:
                sl = sname.lower()
                if not sl:
                    for w in _words(sargs):
                        f.add(_MOBILITY_MAP.get(w.lower(), f"mobility.{w.lower()}"), w)
                    continue
                key = _MOBILITY_MAP.get(sl)
                if sl == "highfieldsaturation" and "carrier" in (sargs + sinner).lower():
                    pass
                f.add(key or f"mobility.{sl}", sname)
            if pargs:
                for sname, sargs, sinner in sub_items(pargs):
                    sl = sname.lower()
                    if not sl:
                        for w in _words(sargs):
                            f.add(_MOBILITY_MAP.get(w.lower(), f"mobility.{w.lower()}"), w)
                        continue
                    key = _MOBILITY_MAP.get(sl)
                    f.add(key or f"mobility.{sl}", sname)
        elif low == "recombination":
            rtext = inner if inner else pargs
            for sname, sargs, sinner in sub_items(rtext):
                sl = sname.lower()
                if not sl:
                    for w in _words(sargs):
                        if w.lower() in _RECOMB_MAP:
                            f.add(_RECOMB_MAP[w.lower()], w)
                    continue
                f.add(_RECOMB_MAP.get(sl, f"recomb.{sl}"), sname)
                if sl == "srh":
                    for t in _words(sargs):
                        if t.lower() in ("dopingdep", "tempdep"):
                            f.add(_RECOMB_MAP[t.lower()], t)
                        elif t.lower() in ("hurkx", "tat", "tunneling"):
                            f.add("recomb.tat", t)
        elif low == "traps":
            f.add("traps", scope or "global")
            tl = (inner + pargs).lower()
            for kind in ("donor", "acceptor", "fixedcharge", "eneutral", "hneutral"):
                if kind in tl.replace(" ", ""):
                    f.add(f"traps.{kind}")
        elif low in ("piezoelectric_polarization", "piezo"):
            f.add("polarization", pargs.strip())
        elif low in ("thermodynamic",):
            f.add("self_heating")
            f.equations.append("Temperature")
        elif low in ("hydrodynamic", "hydrodynamic(electron)", "hydrodynamic(hole)"):
            f.add("hydrodynamic")
        elif low in ("quantumpotential", "equantumpotential", "hquantumpotential"):
            f.add("quantum.density_gradient", name)
            f.equations.append(name)
        elif low in ("densitygradient",):
            f.add("quantum.density_gradient", name)
        elif low == "schrodinger":
            f.add("quantum.schrodinger")
        elif low in ("heterointerfaces", "thermionic"):
            f.add("thermionic_heterointerface", name)
        elif low == "incompleteionization":
            f.add("incomplete_ionization")
        elif low in ("fermi",):
            f.add("statistics.fermi")
        elif low in ("effectiveintrinsicdensity",):
            bgn_raw = (pargs + " " + inner).lower()
            bgn_compact = bgn_raw.replace(" ", "")
            if "nobandgapnarrowing" in bgn_compact:
                f.add("bgn.none")
            elif "klaassen" in bgn_compact:
                f.add("bgn.klaassen", pargs.strip())
            elif "oldslotboom" in bgn_compact or "slotboom" in bgn_compact or not pargs.strip():
                f.add("bgn.slotboom", pargs.strip())
            else:
                tok = re.sub(r"[^a-z0-9_]+", "_", pargs.strip().lower()).strip("_")
                f.add(f"bgn.{tok or 'slotboom'}", pargs.strip())
        elif low in ("analyticte", "nonlocal", "tunneling"):
            f.add("tunneling", name)
        elif low in ("temperature",):
            pass
        elif low in ("areafactor",):
            pass
        elif low in ("molefraction", "xmolefraction"):
            f.add("mole_fraction")
        elif low in ("radiation",):
            f.add("radiation")
        elif low in ("piezoelectric_polarization".lower(),):
            f.add("polarization")
        elif low in ("aniso", "anisotropic"):
            f.add("anisotropic")
        elif low in ("metalworkfunction",):
            pass
        elif low in ("barrierlowering",):
            f.add("barrier_lowering")
        elif low in ("charge",):
            f.add("fixed_charge")
        elif low in ("taumax", "lifetime"):
            pass
        elif low in ("opticalgeneration", "complexrefractiveindex", "optics"):
            f.add("optics", name)
        elif low in ("heatcapacity", "thermalconductivity"):
            f.add("self_heating", name)
        elif pargs == "=VALUE":
            if low == "temperature":
                pass
        else:
            f.raw_unknown.append(name)
    mt = re.search(r"\bTemperature\s*=\s*([\d.eE+-]+)", body)
    if mt:
        try:
            f.temperature = float(mt.group(1))
        except ValueError:
            pass
    if re.search(r"\bTraps\b", body) and "traps" not in f.physics:
        f.add("traps")
    if re.search(r"\be?QuantumPotential\b", body):
        f.add("quantum.density_gradient")
    if re.search(r"\bHydrodynamic\b", body):
        f.add("hydrodynamic")
    if re.search(r"\bThermodynamic\b", body):
        f.add("self_heating")


def _solve_block(body: str, f: Features) -> None:
    for name, args, inner in sub_items(body):
        low = name.lower()
        if low == "quasistationary":
            f.solve_types.append("quasistationary")
            r = Ramp("quasistationary")
            g = re.search(r'Goal\s*\{([^}]*)\}', args + " " + inner)
            for attr, kw in (("initial_step", "InitialStep"), ("max_step", "MaxStep"), ("min_step", "MinStep")):
                ms = re.search(rf"\b{kw}\s*=\s*([-+\d.eE]+)", args, re.I)
                if ms:
                    try:
                        setattr(r, attr, float(ms.group(1)))
                    except ValueError:
                        pass
            if g:
                nm = re.search(r'Name\s*=\s*"?([\w.]+)"?', g.group(1))
                vv = re.search(r'(?:Voltage|Current)\s*=\s*([-+\d.eE@<>*]+)', g.group(1))
                if nm:
                    r.electrode = nm.group(1)
                if vv:
                    try:
                        r.goal = float(vv.group(1))
                    except ValueError:
                        r.goal = None
            f.ramps.append(r)
            _equations(inner, f)
        elif low == "transient":
            f.solve_types.append("transient")
            r = Ramp("transient")
            tf = re.search(r"FinalTime\s*=\s*([\d.eE+-]+)", args)
            if tf:
                r.t_final = float(tf.group(1))
            f.ramps.append(r)
            _equations(inner, f)
        elif low in ("accoupled", "ac") or low.startswith("accoupled"):
            f.solve_types.append("ac")
            f.ramps.append(Ramp("ac"))
        elif low == "coupled":
            _equations(inner, f)
        elif low == "plugin":
            f.add("solve.plugin")
        elif low == "continues":
            pass


def _equations(inner: str, f: Features) -> None:
    for cname, cargs, cinner in sub_items(inner):
        if cname.lower() in ("coupled", "plugin"):
            for w in _words(cinner):
                if w not in f.equations:
                    f.equations.append(w)
            if cname.lower() == "plugin":
                f.add("solve.plugin")
        elif cname.lower() in ("quasistationary",):
            pass
    for w in _words(inner):
        if w in ("Temperature", "eQuantumPotential", "hQuantumPotential", "eTemperature", "hTemperature", "Circuit"):
            if w not in f.equations:
                f.equations.append(w)


def parse_device_deck(text: str) -> Features:
    text = strip_comments(text)
    f = Features(tool="device")
    blocks = top_blocks(text)
    for b in blocks:
        low = b.name.lower()
        f.sections.append(b.name)
        if low == "file":
            for m in re.finditer(r'(\w+)\s*=\s*"([^"]*)"', b.body):
                f.files[m.group(1).lower()] = m.group(2)
        elif low == "electrode":
            for e in _parse_kv_entries(b.body):
                nm = e.get("name", "")
                if nm:
                    f.electrodes[nm] = e
                    if "schottky" in e or "barrier" in e:
                        f.add("contact.schottky", nm)
                    if "resist" in e or "distresist" in e:
                        f.add("contact.resistive", nm)
                    if "current" in e:
                        f.add("contact.current_boundary", nm)
                    if "charge" in e:
                        f.add("contact.charge_boundary", nm)
        elif low == "thermode":
            f.add("thermode")
            for e in _parse_kv_entries(b.body):
                if e.get("name"):
                    f.electrodes.setdefault(e["name"], e)
        elif low == "physics":
            _physics_block(b.args, b.body, f)
        elif low == "math":
            for m in re.finditer(r"(-?\w+)\s*(?:\((\w+)\))?\s*(?:=\s*([^\s]+))?", b.body):
                f.math[m.group(1)] = m.group(3) or ""
            if re.search(r"\bAvalderivatives\b", b.body, re.I):
                f.add("recomb.avalanche", "Avalderivatives")
            if re.search(r"-?IncompleteNewton", b.body):
                pass
            if re.search(r"\b(NonlocalPath|Nonlocal)\b", b.body):
                f.add("tunneling", "NonlocalPath")
            if re.search(r"\bCNormPrint\b", b.body):
                pass
            if re.search(r"\bComputeIonizationIntegrals\b", b.body):
                f.add("ionization_integrals")
        elif low == "solve":
            _solve_block(b.body, f)
        elif low == "system":
            f.mixed_mode = True
            f.add("mixed_mode")
        elif low == "device":
            f.mixed_mode = True
        elif low == "raytrace" or low == "optics" or low == "opticalgeneration":
            f.add("optics", b.name)
        elif low in ("currentplot", "plot"):
            pass
        elif low == "trap":
            f.add("traps")
    if "transient" in f.solve_types:
        pass
    # trap kinetics require transient for trap transients; handled by decide
    if f.mixed_mode and "mixed_mode" not in f.physics:
        f.add("mixed_mode")
    f.solve_types = sorted(set(f.solve_types))
    f.materials = list(dict.fromkeys(f.materials))
    return f


# --------------------------------------------------------------------------- #
# structure / process inputs
# --------------------------------------------------------------------------- #

_SEMI_3D = re.compile(GEO_PREFIX + r"create-(cuboid|cylinder|sphere|polygon|prism|ellipsoid)|" + GEO_PREFIX + r"set-default-dimension\s+3|\b" + STRUCT_3D + r"\b", re.I)


def parse_structure_input(text: str) -> dict[str, Any]:
    t = strip_comments(text, scheme=True)
    info: dict[str, Any] = {"tool": "structure"}
    info["dimension"] = 3 if _SEMI_3D.search(t) else 2
    mats = re.findall(GEO_PREFIX + r'create-\w+\s+\(position[^)]*\)\s*(?:\(position[^)]*\)\s*)*"([\w]+\.?(?:\w+)?)"', t)
    mats += re.findall(GEO_PREFIX + r'create-(?:rectangle|cuboid|polygon)[^(]*\(.*?\)\s*"([\w]+)"', t)
    mats += re.findall(r'"(Silicon|Oxide|Nitride|PolySilicon|GaN|AlGaN|AlN|SiC|4H-SiC|GaAs|Aluminum|Gold|Copper|Tungsten|TiNitride|HfO2|Polysilicon|Gas)"', t)
    info["materials"] = sorted(set(mats))
    info["contacts"] = sorted(set(re.findall(GEO_PREFIX + r'define-contact-set\s+"([^"]+)"', t)))
    info["defines"] = {m.group(1): m.group(2) for m in re.finditer(r"\(define\s+([\w-]+)\s+([-+\d.eE@]+)\s*\)", t)}
    info["n_regions"] = len(re.findall(GEO_PREFIX + r"create-", t))
    info["refinement"] = len(re.findall(DR_PREFIX + r"define-refinement", t))
    return info


_PROCESS_STEPS = [
    "deposit", "etch", "implant", "diffuse", "oxidation", "strip", "photo", "transform",
    "mgoals", "refinebox", "line", "region", "init", "mask", "beam", "epitaxy", "cmp",
]


def parse_process_input(text: str) -> dict[str, Any]:
    t = strip_comments(text)
    # process decks also accept # comments
    t = re.sub(r"(?m)^\s*#.*$", "", t)
    info: dict[str, Any] = {"tool": "process"}
    steps: dict[str, int] = {}
    for s in _PROCESS_STEPS:
        c = len(re.findall(rf"(?mi)^\s*{s}\b", t))
        if c:
            steps[s] = c
    info["steps"] = steps
    info["dimension"] = 3 if re.search(r"(?i)\b(3d|dimension\s*=?\s*3)\b", t) else 2
    info["materials"] = sorted(set(re.findall(r"(?i)material\s*=\s*\{?\s*(\w+)", t)))
    return info


def structure_info(paths: list[str]) -> dict[str, Any]:
    """Summarise structure/process inputs that define the structure for a device run."""
    from pathlib import Path

    out: dict[str, Any] = {"dimension": 2, "materials": [], "structure": [], "process": [], "process_steps": {}}
    for p in paths:
        try:
            text = Path(p).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        low = p.lower()
        if low.endswith("_fps.cmd") or PROCESS_TOOL in Path(p).name.lower():
            info = parse_process_input(text)
            out["process"].append(p)
            for k, v in info["steps"].items():
                out["process_steps"][k] = out["process_steps"].get(k, 0) + v
        else:
            info = parse_structure_input(text)
            out["structure"].append(p)
        out["dimension"] = max(out["dimension"], int(info.get("dimension", 2)))
        for m in info.get("materials", []):
            if m not in out["materials"]:
                out["materials"].append(m)
    return out
