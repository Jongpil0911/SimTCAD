"""User reference data (measured, literature simulation, analytic) with unit normalization."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import posixpath
import re
from typing import Any, Mapping, Sequence
import warnings
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

TAGS = ("measured", "simulated-literature", "analytic")
EXTENSIONS = (".csv", ".tsv", ".txt", ".xlsx")
LENGTH_CM = {"cm": 1.0, "mm": 0.1, "um": 1e-4, "nm": 1e-7, "m": 100.0}
AMPERE = {"A": 1.0, "mA": 1e-3, "uA": 1e-6, "nA": 1e-9, "pA": 1e-12, "fA": 1e-15}


def _norm_unit(unit: str) -> str:
    return str(unit).strip().replace("μ", "u").replace("µ", "u").replace(" ", "")


def width_cm(meta: Mapping[str, Any] | None, units: Mapping[str, str] | None = None) -> float | None:
    """Device width in cm. Numeric W requires units['W'] or meta['W_unit']."""
    meta = dict(meta or {})
    units = dict(units or {})
    value = None
    unit = None
    if meta.get("W") is not None:
        value = meta["W"]
        unit = units.get("W") or units.get("width") or meta.get("W_unit")
    else:
        for u in LENGTH_CM:
            if f"W_{u}" in meta:
                value, unit = meta[f"W_{u}"], u
                break
        if value is None and "width_cm" in meta:
            value, unit = meta["width_cm"], "cm"
    if value is None:
        return None
    if isinstance(value, Mapping):
        unit = value.get("unit", unit)
        value = value.get("value")
    if isinstance(value, str):
        m = re.fullmatch(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*?)\s*", value)
        if not m:
            raise ValueError(f"Invalid device width W={value!r}")
        value = float(m.group(1))
        if m.group(2):
            unit = m.group(2)
    if unit is None:
        raise ValueError("Device width W needs a unit: use W='10um', units={'W':'um'}, or meta W_unit")
    unit = _norm_unit(unit)
    if unit not in LENGTH_CM:
        raise ValueError(f"Unsupported width unit {unit!r}; expected one of {sorted(LENGTH_CM)}")
    w = float(value) * LENGTH_CM[unit]
    if not np.isfinite(w) or w <= 0:
        raise ValueError(f"Device width must be positive, got {value}")
    return w


def current_factor(unit: str, w_cm: float | None = None) -> float:
    """Multiplicative factor converting a current unit into A/cm."""
    u = _norm_unit(unit)
    num, sep, den = u.partition("/")
    if num not in AMPERE:
        raise ValueError(f"Unsupported current unit {unit!r}; expected A, A/mm, A/cm, A/um (or mA, uA, ...)")
    f = AMPERE[num]
    if not sep:
        if w_cm is None:
            raise ValueError("Absolute current unit %r requires the device width in meta W" % unit)
        return f / w_cm
    if den not in LENGTH_CM:
        raise ValueError(f"Unsupported current unit {unit!r}")
    return f / LENGTH_CM[den]


def convert_current(values: Any, from_unit: str, to_unit: str = "A/cm", w_cm: float | None = None) -> np.ndarray:
    return np.asarray(values, dtype=float) * current_factor(from_unit, w_cm) / current_factor(to_unit, w_cm)


def _header_unit(name: str) -> str | None:
    m = re.search(r"[\(\[]\s*([^()\[\]]+?)\s*[\)\]]\s*$", name)
    return m.group(1).strip() if m else None


def _col_index(ref: str) -> int:
    n = 0
    for ch in ref:
        if not ch.isalpha():
            break
        n = n * 26 + ord(ch.upper()) - 64
    return max(n - 1, 0)


def _read_xlsx_builtin(path: Path, sheet: str | int | None) -> list[list[str]]:
    """Minimal XLSX reader used only when openpyxl is not installed."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = wb.findall("m:sheets/m:sheet", ns)
        if not sheets:
            raise ValueError(f"No worksheets in {path}")
        if sheet is None:
            sh = sheets[0]
        elif isinstance(sheet, int):
            sh = sheets[sheet]
        else:
            found = [s for s in sheets if s.attrib.get("name") == sheet]
            if not found:
                raise KeyError(f"Worksheet {sheet!r} not found in {path}")
            sh = found[0]
        rid = sh.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = next((r.attrib["Target"] for r in rels if r.attrib.get("Id") == rid), None)
        if target is None:
            raise ValueError(f"Cannot locate worksheet data in {path}")
        name = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sst = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sst.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        root = ET.fromstring(z.read(name))
        rows: list[list[str]] = []
        for row in root.findall("m:sheetData/m:row", ns):
            vals: list[str] = []
            for c in row.findall("m:c", ns):
                idx = _col_index(c.attrib["r"]) if "r" in c.attrib else len(vals)
                t = c.attrib.get("t", "")
                v = c.find("m:v", ns)
                text = v.text if v is not None and v.text is not None else ""
                if t == "s" and text:
                    text = shared[int(text)]
                elif t == "inlineStr":
                    text = "".join(e.text or "" for e in c.findall(".//m:t", ns))
                while len(vals) <= idx:
                    vals.append("")
                vals[idx] = text
            rows.append(vals)
        return rows


def _read_table(path: Path, sheet: str | int | None = None) -> tuple[list[str], list[list[str]]]:
    suffix = path.suffix.lower()
    rows: list[list[str]] = []
    if suffix == ".xlsx":
        try:
            import openpyxl  # type: ignore
        except ImportError:
            rows = _read_xlsx_builtin(path, sheet)
        else:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                if sheet is None:
                    ws = wb.worksheets[0]
                elif isinstance(sheet, int):
                    ws = wb.worksheets[sheet]
                else:
                    ws = wb[sheet]
                for row in ws.iter_rows(values_only=True):
                    rows.append(["" if v is None else str(v) for v in row])
            finally:
                wb.close()
    elif suffix in (".csv", ".tsv", ".txt"):
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
        if not lines:
            raise ValueError(f"No data in {path}")
        first = lines[0]
        if suffix == ".tsv":
            delim = "\t"
        elif suffix == ".csv":
            delim = ";" if ";" in first and "," not in first else ","
        else:
            delim = "\t" if "\t" in first else ("," if "," in first else ";")
        rows = [list(r) for r in csv.reader(lines, delimiter=delim)]
    else:
        raise ValueError(f"Unsupported measurement file {path.name!r}; expected CSV, TSV, or XLSX")
    rows = [r for r in rows if any(str(c).strip() for c in r)]
    if len(rows) < 2:
        raise ValueError(f"No data rows in {path}")
    header = [str(c).strip() for c in rows[0]]
    if len(set(header)) != len(header):
        raise ValueError(f"Duplicate column names in {path}: {header}")
    return header, rows[1:]


def _resolve_column(header: list[str], name: str) -> str:
    if name in header:
        return name
    matches = []
    for h in header:
        base = re.sub(r"\s*[\(\[]\s*[^()\[\]]+?\s*[\)\]]\s*$", "", h).strip()
        if base.lower() == str(name).lower():
            matches.append(h)
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f"Column {name!r} not found uniquely. Available columns: {header}")


def _float(v: Any) -> float:
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return float("nan")


def drain_bias_of(name: str) -> float | None:
    """Extract Vd from a label such as 'Vd=0.05', 'Id_Vd_1.0V', or 'Vds 1 V'."""
    m = re.search(r"(?i)(?:vd|vds)\s*[:=_]?\s*([-+]?\d+(?:\.\d*)?)", name)
    return float(m.group(1)) if m else None


@dataclass
class ReferenceCurve:
    name: str
    x: np.ndarray   # [V]
    y: np.ndarray   # [A/cm]
    vd: float | None = None


@dataclass
class Measurement:
    """Reference curves loaded from one file; all currents are normalized to A/cm."""

    path: Path
    x_name: str
    y_names: list[str]
    curves: dict[str, ReferenceCurve]
    meta: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    width_cm: float | None = None

    @property
    def tag(self) -> str:
        return str(self.meta.get("tag", "measured"))

    @property
    def x(self) -> np.ndarray:
        return next(iter(self.curves.values())).x

    @property
    def y(self) -> np.ndarray:
        return next(iter(self.curves.values())).y

    def current(self, curve: str | None = None, unit: str = "A/cm") -> np.ndarray:
        c = next(iter(self.curves.values())) if curve is None else self.curves[curve]
        return convert_current(c.y, "A/cm", unit, self.width_cm)

    def provenance(self) -> dict[str, Any]:
        return {
            "file": str(self.path),
            "tag": self.tag,
            "meta": dict(self.meta),
            "source": dict(self.source),
            "original_units": dict(self.units),
            "normalized_units": {"x": "V", "y": "A/cm"},
            "width_cm": self.width_cm,
            "warnings": list(self.warnings),
        }


def discover_measurements(*roots: str | Path, deck: str | Path | None = None) -> list[Path]:
    """Find data files under project measurements/ directories (cwd and near the loaded deck)."""
    dirs: list[Path] = []
    starts = [Path(r) for r in roots] if roots else [Path.cwd()]
    if deck is not None:
        starts.append(Path(deck).resolve().parent)
    for start in starts:
        start = start.resolve()
        if start.name == "measurements" and start not in dirs:
            dirs.append(start)
        for base in [start, *start.parents]:
            d = base / "measurements"
            if d.is_dir() and d not in dirs:
                dirs.append(d)
            if (base / ".git").exists() or (base / "pyproject.toml").exists():
                break
    files: list[Path] = []
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.name.startswith(("~$", ".")):
                rp = p.resolve()
                if rp not in files:
                    files.append(rp)
    return files


def locate_measurement(path: str | Path, deck: str | Path | None = None) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    found = discover_measurements(deck=deck)
    matches = [f for f in found if f.name == str(path) or f.stem == str(path)
               or str(f).endswith("/measurements/" + str(path))]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileNotFoundError(f"Measurement {path} is ambiguous: {[str(m) for m in matches]}")
    raise FileNotFoundError(f"Measurement file not found: {path}")


def _sidecar(path: Path) -> dict[str, Any]:
    for cand in (path.with_name(path.name + ".json"), path.with_suffix(".json")):
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"Measurement metadata {cand} must be a JSON object")
            return data
    return {}


def load_measurement(
    path: str | Path,
    x: str | None = None,
    y: str | Sequence[str] | None = None,
    units: Mapping[str, str] | None = None,
    meta: Mapping[str, Any] | None = None,
    *,
    source: Mapping[str, Any] | None = None,
    sheet: str | int | None = None,
    group_by: str | None = None,
) -> Measurement:
    """Load reference curves from CSV, TSV, or XLSX and normalize currents to A/cm.

    y may be one column, a list of columns, or "*" (every other column,
    e.g. one column per drain bias). group_by splits a long-format table.
    A sidecar <filename>.json next to the data can store the same arguments;
    explicit arguments override it.
    """
    p = locate_measurement(path)
    side = _sidecar(p)
    x = x if x is not None else side.get("x")
    y = y if y is not None else side.get("y")
    sheet = sheet if sheet is not None else side.get("sheet")
    group_by = group_by if group_by is not None else side.get("group_by")
    unit_map = {**dict(side.get("units", {})), **dict(units or {})}
    md = {**dict(side.get("meta", {})), **dict(meta or {})}
    src = {**dict(side.get("source", {}) or {}), **dict(md.get("source", {}) or {}), **dict(source or {})}

    tag = str(md.get("tag", "measured"))
    if tag not in TAGS:
        raise ValueError(f"Unknown tag {tag!r}; expected one of {TAGS}")
    md["tag"] = tag
    if tag == "simulated-literature" and (not md.get("tool") or not md.get("model")):
        raise ValueError("tag='simulated-literature' requires meta 'tool' and 'model'")
    if src:
        md["source"] = src

    notes: list[str] = []
    header, rows = _read_table(p, sheet)
    xcol = _resolve_column(header, x) if x is not None else header[0]
    gcol = _resolve_column(header, group_by) if group_by else None
    if y is None:
        others = [h for h in header if h not in (xcol, gcol)]
        requested = others[:1]
    elif isinstance(y, str) and y == "*":
        requested = [h for h in header if h not in (xcol, gcol)]
    elif isinstance(y, str):
        requested = [y]
    else:
        requested = list(y)
    if not requested:
        raise ValueError(f"No current columns selected in {p}")
    ycols = [_resolve_column(header, name) for name in requested]
    if xcol in ycols:
        raise ValueError("x and y must be different columns")

    def find_unit(original: str, col: str, generic: str) -> str | None:
        for key in (original, col, generic):
            if key in unit_map:
                return str(unit_map[key])
        return _header_unit(col)

    xu = find_unit(x or xcol, xcol, "x")
    if xu is None:
        xu = "V"
        notes.append(f"No unit given for {xcol}; assuming V")
    xu = _norm_unit(xu)
    xfactors = {"V": 1.0, "mV": 1e-3, "kV": 1e3}
    if xu not in xfactors:
        raise ValueError(f"Unsupported voltage unit {xu!r}")
    w = width_cm(md, unit_map)
    xi = header.index(xcol)

    def cell(row: list[str], i: int) -> str:
        return row[i] if i < len(row) else ""

    groups: list[tuple[str | None, list[list[str]]]] = [(None, rows)]
    if gcol is not None:
        gi = header.index(gcol)
        buckets: dict[str, list[list[str]]] = {}
        for row in rows:
            buckets.setdefault(cell(row, gi).strip(), []).append(row)
        groups = list(buckets.items())

    curves: dict[str, ReferenceCurve] = {}
    recorded_units = {x or xcol: xu}
    for original, col in zip(requested, ycols):
        yu = find_unit(original, col, "y")
        if yu is None:
            yu = "A/cm"
            notes.append(f"No current unit given for {col}; assuming A/cm")
        yu = _norm_unit(yu)
        factor = current_factor(yu, w)
        recorded_units[original] = yu
        yi = header.index(col)
        for g, grows in groups:
            if g is None:
                name = original
            else:
                name = f"{gcol}={g}" if len(ycols) == 1 else f"{original} {gcol}={g}"
            xv = np.array([_float(cell(r, xi)) for r in grows], dtype=float) * xfactors[xu]
            yv = np.array([_float(cell(r, yi)) for r in grows], dtype=float) * factor
            ok = np.isfinite(xv) & np.isfinite(yv)
            dropped = int(np.count_nonzero(~ok))
            if dropped:
                notes.append(f"{name}: skipped {dropped} missing or non-numeric point(s)")
            xv, yv = xv[ok], yv[ok]
            if xv.size < 2:
                raise ValueError(f"Curve {name!r} in {p} has fewer than 2 numeric points")
            if np.any(np.diff(xv) <= 0):
                uniq, inv = np.unique(xv, return_inverse=True)
                if uniq.size != xv.size:
                    notes.append(f"{name}: repeated x values averaged")
                else:
                    notes.append(f"{name}: values sorted by ascending voltage")
                sums = np.zeros_like(uniq)
                np.add.at(sums, inv, yv)
                yv = sums / np.bincount(inv)
                xv = uniq
            if xv.size < 2:
                raise ValueError(f"Curve {name!r} has fewer than 2 distinct voltages")
            curves[name] = ReferenceCurve(name=name, x=xv, y=yv, vd=drain_bias_of(col if g is None else name))

    for note in notes:
        if note.startswith("No "):
            warnings.warn(note, stacklevel=2)
    return Measurement(path=p, x_name=x or xcol, y_names=list(requested), curves=curves,
                       meta=md, source=src, units=recorded_units, warnings=notes, width_cm=w)
