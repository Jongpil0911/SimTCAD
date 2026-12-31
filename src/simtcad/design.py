"""Blender-style 2D structure design API (simtcad.design).

Every modelling operation is a plain method call that

* returns a handle (Region) that later calls can reference,
* appends one reproducible Python statement to structure.history,

so a structure can always be written back out as a script
(s.to_script("dev.py")) or saved (s.save("dev.ots")).  This is the basis for
the planned viewer, where GUI actions will be recorded as the same calls.

Geometry is stored as constructive-solid-geometry (CSG) trees of polygons.
The 2D drift-diffusion solver uses a structured tensor-product mesh, so shapes
are rasterised onto that mesh by cell-centre inclusion; axis-aligned edges are
snapped to grid lines placed at the shape vertices.

Units: coordinates in the structure unit (default micrometres), doping in cm^-3.
"""

from __future__ import annotations

import json
import keyword
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from simtcad.geom.mesh2d import BulkTrap, Contact, Mesh2D, SheetCharge, SurfaceTrap
from simtcad.materials import Material, get_material

__all__ = ["Structure2D", "Region", "DesignError", "GeometryError", "DOPANT_TYPES"]

_FMT = "simtcad-structure"
_VERSION = 1

#: dopant species -> electrical type
DOPANT_TYPES: dict[str, str] = {
    "boron": "acceptor", "b": "acceptor", "aluminum": "acceptor", "aluminium": "acceptor",
    "gallium": "acceptor", "indium": "acceptor", "magnesium": "acceptor", "mg": "acceptor",
    "acceptor": "acceptor",
    "arsenic": "donor", "as": "donor", "phosphorus": "donor",
    "antimony": "donor", "sb": "donor", "silicon": "donor", "nitrogen": "donor",
    "donor": "donor",
}

_UNIT_TO_UM = {"um": 1.0, "nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}


class DesignError(ValueError):
    """Invalid design operation or inconsistent structure."""


class GeometryError(DesignError):
    """Invalid or ambiguous geometry (e.g. overlapping regions without priority)."""


# --------------------------------------------------------------------------- #
# CSG geometry
# --------------------------------------------------------------------------- #

def _poly_contains(pts: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon test (vectorised ray casting)."""
    inside = np.zeros(X.shape, dtype=bool)
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        if y1 == y2:
            continue
        cond = (y1 > Y) != (y2 > Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = x1 + (Y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (X < xint)
    return inside


def _poly_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


@dataclass
class _Geom:
    kind: str  # "poly" | "union" | "intersect" | "subtract"
    pts: np.ndarray | None = None
    children: tuple["_Geom", ...] = ()

    def contains(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        if self.kind == "poly":
            assert self.pts is not None
            return _poly_contains(self.pts, X, Y)
        masks = [c.contains(X, Y) for c in self.children]
        out = masks[0].copy()
        for m in masks[1:]:
            if self.kind == "union":
                out |= m
            elif self.kind == "intersect":
                out &= m
            elif self.kind == "subtract":
                out &= ~m
            else:
                raise DesignError(f"unknown geometry kind {self.kind!r}")
        return out

    def vertices(self) -> np.ndarray:
        if self.kind == "poly":
            assert self.pts is not None
            return self.pts
        return np.vstack([c.vertices() for c in self.children])

    def edges(self) -> list[tuple[np.ndarray, np.ndarray]]:
        if self.kind == "poly":
            assert self.pts is not None
            p = self.pts
            return [(p[i], p[(i + 1) % len(p)]) for i in range(len(p))]
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for c in self.children:
            out.extend(c.edges())
        return out

    def bounds(self) -> tuple[float, float, float, float]:
        v = self.vertices()
        return float(v[:, 0].min()), float(v[:, 1].min()), float(v[:, 0].max()), float(v[:, 1].max())


def _box_geom(x0: float, y0: float, x1: float, y1: float) -> _Geom:
    xa, xb = sorted((float(x0), float(x1)))
    ya, yb = sorted((float(y0), float(y1)))
    if xb - xa <= 0 or yb - ya <= 0:
        raise GeometryError(f"degenerate box ({x0}, {y0}) - ({x1}, {y1})")
    return _Geom("poly", pts=np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]], dtype=float))


def _near_boundary(geom: _Geom, X: np.ndarray, Y: np.ndarray, tol: float) -> np.ndarray:
    out = np.zeros(X.shape, dtype=bool)
    for p, q in geom.edges():
        dx, dy = q[0] - p[0], q[1] - p[1]
        L2 = dx * dx + dy * dy
        if L2 == 0:
            continue
        t = np.clip(((X - p[0]) * dx + (Y - p[1]) * dy) / L2, 0.0, 1.0)
        dist = np.hypot(X - (p[0] + t * dx), Y - (p[1] + t * dy))
        out |= dist <= tol
    return out


def _geom_covers_nodes(geom: _Geom, X: np.ndarray, Y: np.ndarray, tol: float) -> np.ndarray:
    """Nodes inside the shape or on its boundary."""
    mk = geom.contains(X, Y)
    bnd = _near_boundary(geom, X, Y, 10 * tol)
    if bnd.any():
        for ddx, ddy in ((tol, 0), (-tol, 0), (0, tol), (0, -tol)):
            mk |= bnd & geom.contains(X + ddx, Y + ddy)
    return mk | bnd


# --------------------------------------------------------------------------- #
# Handles and operations
# --------------------------------------------------------------------------- #

class Region:
    """Handle to a named shape created by a design operation.

    Pass a Region (or its name) to later operations such as dope, contact,
    union or subtract.
    """

    def __init__(self, structure: "Structure2D", name: str, geom: _Geom, material: str | None,
                 priority: int | None = None, physical: bool = True,
                 material_kwargs: dict[str, Any] | None = None) -> None:
        self.structure = structure
        self.name = name
        self.geom = geom
        self.material = material
        self.priority = priority
        self.physical = physical  # False for helper shapes used only in booleans
        self.material_kwargs = dict(material_kwargs or {})
        self.alive = True

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.geom.bounds()

    def area(self, n: int = 600) -> float:
        """Approximate area [unit^2] by fine sampling."""
        x0, y0, x1, y1 = self.bounds
        xs = np.linspace(x0, x1, n + 1)
        ys = np.linspace(y0, y1, n + 1)
        X, Y = np.meshgrid(0.5 * (xs[:-1] + xs[1:]), 0.5 * (ys[:-1] + ys[1:]))
        return float(self.geom.contains(X, Y).sum() * (xs[1] - xs[0]) * (ys[1] - ys[0]))

    def __repr__(self) -> str:
        return f"Region({self.name!r}, material={self.material!r})"


@dataclass
class _Op:
    method: str
    args: tuple
    kwargs: dict
    result: str | None = None
    returns_region: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "args": _jsonable(self.args), "kwargs": _jsonable(self.kwargs),
                "result": self.result, "returns_region": self.returns_region}


def _jsonable(v: Any) -> Any:
    if isinstance(v, Region):
        return {"$region": v.name}
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, Path):
        return str(v)
    return v


def _srcref(v: Any, names: dict[str, str]) -> str:
    if isinstance(v, Region):
        return names.get(v.name, repr(v.name))
    if isinstance(v, dict) and "$region" in v:
        return names.get(v["$region"], repr(v["$region"]))
    if isinstance(v, tuple):
        inner = ", ".join(_srcref(x, names) for x in v)
        return "(" + inner + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, list):
        return "[" + ", ".join(_srcref(x, names) for x in v) + "]"
    if isinstance(v, np.ndarray):
        return "[" + ", ".join(repr(float(x)) for x in v.ravel()) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k!r}: {_srcref(x, names)}" for k, x in v.items()) + "}"
    if isinstance(v, np.floating):
        return repr(float(v))
    if isinstance(v, np.integer):
        return repr(int(v))
    return repr(v)


def _ident(name: str, used: set[str]) -> str:
    s = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name))
    if not s or s[0].isdigit():
        s = "r_" + s
    if keyword.iskeyword(s) or s in ("s", "ot", "dev"):
        s += "_"
    base, k = s, 2
    while s in used:
        s = f"{base}_{k}"
        k += 1
    used.add(s)
    return s


def _profile_values(d: dict[str, Any], X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    prof = d["profile"]
    peak = float(d["peak"])
    if prof == "uniform":
        return np.full(X.shape, peak)
    if prof == "gaussian":
        cx, cy = d["center"]
        sx, sy = d["sigma"]
        val = np.full(X.shape, peak)
        if sx is not None:
            val = val * np.exp(-0.5 * ((X - cx) / sx) ** 2)
        if sy is not None:
            val = val * np.exp(-0.5 * ((Y - cy) / sy) ** 2)
        return val
    if prof == "erf":
        from scipy.special import erf
        coord = X if d["axis"] == "x" else Y
        sgn = 1.0 if d["side"] in ("+", "high", "right", "top") else -1.0
        return 0.5 * peak * (1.0 + sgn * erf((coord - d["position"]) / (math.sqrt(2.0) * d["sigma"])))
    raise DesignError(f"unknown doping profile {prof!r} (uniform, gaussian, erf)")


# --------------------------------------------------------------------------- #
# Structure
# --------------------------------------------------------------------------- #

class Structure2D:
    """Recordable 2D device structure builder.

    Example::

        import simtcad as ot
        s = ot.Structure2D("pn", units="um")
        si = s.rect("si", (0, 0), (2, 0.5), material="Si")
        s.dope((0, 0, 1, 0.5), "boron", 1e16, closed={"x1": False})
        s.dope((1, 0, 2, 0.5), "phosphorus", 1e16, closed={"x0": False})
        s.contact("anode", side="left")
        s.contact("cathode", side="right")
        s.mesh(max_size=0.05)
        dev = s.to_device()
    """

    def __init__(self, name: str = "structure", units: str = "um", width: float = 1.0,
                 background: str | None = None) -> None:
        if units not in _UNIT_TO_UM:
            raise DesignError(f"unknown units {units!r}; choose from {sorted(_UNIT_TO_UM)}")
        self.name = str(name)
        self.units = units
        self.width = float(width)  # out-of-plane width [cm]
        self.background = background
        self.regions: dict[str, Region] = {}
        self._order: list[str] = []
        self._dopings: list[dict[str, Any]] = []
        self._contacts: list[dict[str, Any]] = []
        self._mesh: dict[str, Any] = {"max_size": None, "max_size_x": None, "max_size_y": None,
                                      "x_lines": [], "y_lines": [], "x": None, "y": None, "refine": []}
        self._extras: dict[str, Any] = {"bulk_traps": [], "surface_traps": [], "sheet_charges": [],
                                        "auto_polarization": False, "polarization_scale": 1.0,
                                        "channel_2deg": None, "region_ids": {}}
        self._ops: list[_Op] = []
        self._mesh_cache: Mesh2D | None = None
        self.warnings: list[str] = []

    # -- bookkeeping -------------------------------------------------------- #
    @property
    def history(self) -> list[str]:
        """Recorded operations as Python source lines (without the header)."""
        return self._render_ops()

    @property
    def operations(self) -> list[dict[str, Any]]:
        """Recorded operations as serialisable dictionaries."""
        return [op.to_dict() for op in self._ops]

    def _log(self, method: str, args: tuple, kwargs: dict, result: Region | None = None) -> None:
        kw = {k: v for k, v in kwargs.items() if v is not None}
        self._ops.append(_Op(method, tuple(args), kw, result.name if result is not None else None,
                             result is not None))
        self._mesh_cache = None

    def _resolve(self, ref: Any) -> Region:
        if isinstance(ref, Region):
            if ref.structure is not self:
                raise DesignError(f"region {ref.name!r} belongs to another structure")
            if not ref.alive:
                raise DesignError(f"region {ref.name!r} was consumed by a boolean operation")
            return ref
        if isinstance(ref, str):
            if ref not in self.regions or not self.regions[ref].alive:
                raise DesignError(f"unknown region {ref!r}; defined: {sorted(n for n, r in self.regions.items() if r.alive)}")
            return self.regions[ref]
        raise DesignError(f"expected a Region or region name, got {ref!r}")

    def _new_name(self, name: str | None, prefix: str) -> str:
        if name is None:
            k = 1
            while f"{prefix}{k}" in self.regions:
                k += 1
            return f"{prefix}{k}"
        name = str(name)
        if name in self.regions:
            raise DesignError(f"region name {name!r} already exists")
        return name

    def _add_region(self, name: str, geom: _Geom, material: str | None, priority: int | None,
                    physical: bool, material_kwargs: dict[str, Any] | None = None) -> Region:
        r = Region(self, name, geom, material, priority, physical, material_kwargs)
        self.regions[name] = r
        if physical:
            self._order.append(name)
        return r

    @staticmethod
    def _check_material(material: str, kwargs: dict[str, Any]) -> Material:
        try:
            return get_material(material, **kwargs)
        except ValueError as exc:
            raise DesignError(str(exc)) from None
        except TypeError as exc:
            raise DesignError(f"invalid material options for {material!r}: {exc}") from None

    # -- primitives --------------------------------------------------------- #
    def rect(self, name: str, p0: Sequence[float], p1: Sequence[float], material: str | None = "Si",
             priority: int | None = None, helper: bool = False, **material_kwargs: Any) -> Region:
        """Axis-aligned rectangle from corner p0 to corner p1.

        helper=True creates a shape that is only used as an operand of boolean
        operations and is not placed in the device.
        """
        nm = self._new_name(name, "rect")
        g = _box_geom(p0[0], p0[1], p1[0], p1[1])
        if material is not None and not helper:
            self._check_material(material, material_kwargs)
        r = self._add_region(nm, g, material, priority, not helper, material_kwargs)
        self._log("rect", (nm, tuple(map(float, p0)), tuple(map(float, p1))),
                  {"material": material, "priority": priority, "helper": helper or None, **material_kwargs}, r)
        return r

    def polygon(self, name: str, points: Sequence[Sequence[float]], material: str | None = "Si",
                priority: int | None = None, helper: bool = False, **material_kwargs: Any) -> Region:
        """Simple polygon given as a list of (x, y) vertices."""
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        if len(pts) < 3:
            raise GeometryError(f"polygon {name!r} needs at least 3 vertices")
        a = _poly_area(pts)
        if abs(a) <= 0:
            raise GeometryError(f"polygon {name!r} has zero area")
        if a < 0:
            pts = pts[::-1].copy()
        nm = self._new_name(name, "poly")
        if material is not None and not helper:
            self._check_material(material, material_kwargs)
        r = self._add_region(nm, _Geom("poly", pts=pts), material, priority, not helper, material_kwargs)
        self._log("polygon", (nm, [tuple(map(float, p)) for p in pts]),
                  {"material": material, "priority": priority, "helper": helper or None, **material_kwargs}, r)
        return r

    def circle(self, name: str, center: Sequence[float], radius: float, material: str | None = "Si",
               segments: int = 64, priority: int | None = None, helper: bool = False,
               **material_kwargs: Any) -> Region:
        """Circle approximated by a regular polygon with segments vertices."""
        if radius <= 0 or segments < 8:
            raise GeometryError("circle needs radius > 0 and at least 8 segments")
        t = np.linspace(0.0, 2.0 * np.pi, int(segments), endpoint=False)
        pts = np.column_stack([center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)])
        nm = self._new_name(name, "circle")
        if material is not None and not helper:
            self._check_material(material, material_kwargs)
        r = self._add_region(nm, _Geom("poly", pts=pts), material, priority, not helper, material_kwargs)
        self._log("circle", (nm, tuple(map(float, center)), float(radius)),
                  {"material": material, "segments": int(segments) if segments != 64 else None,
                   "priority": priority, "helper": helper or None, **material_kwargs}, r)
        return r

    # -- booleans ----------------------------------------------------------- #
    def _boolean(self, kind: str, name: str | None, operands: Sequence[Any], material: str | None,
                 priority: int | None, helper: bool, consume: bool, material_kwargs: dict[str, Any]) -> Region:
        if len(operands) < 2:
            raise GeometryError(f"{kind} needs at least two operands")
        regs = [self._resolve(o) for o in operands]
        nm = self._new_name(name, kind)
        g = _Geom(kind, children=tuple(r.geom for r in regs))
        if material is None:
            material = regs[0].material
            if not material_kwargs:
                material_kwargs = dict(regs[0].material_kwargs)
        if priority is None:
            priority = regs[0].priority
        if material is not None and not helper:
            self._check_material(material, material_kwargs)
        if consume:
            for r in regs:
                r.alive = False
                if r.name in self._order:
                    self._order.remove(r.name)
        r = self._add_region(nm, g, material, priority, not helper, material_kwargs)
        self._log(kind, (nm, *regs),
                  {"material": material, "priority": priority, "helper": helper or None,
                   "consume": None if consume else False, **material_kwargs}, r)
        return r

    def union(self, name: str | None, a: Any, b: Any, *rest: Any, material: str | None = None,
              priority: int | None = None, helper: bool = False, consume: bool = True,
              **material_kwargs: Any) -> Region:
        """Union of two or more shapes. Operands are consumed (removed from the device) unless consume=False."""
        return self._boolean("union", name, (a, b, *rest), material, priority, helper, consume, material_kwargs)

    def intersect(self, name: str | None, a: Any, b: Any, *rest: Any, material: str | None = None,
                  priority: int | None = None, helper: bool = False, consume: bool = True,
                  **material_kwargs: Any) -> Region:
        """Intersection of two or more shapes."""
        return self._boolean("intersect", name, (a, b, *rest), material, priority, helper, consume, material_kwargs)

    def subtract(self, name: str | None, base: Any, *tools: Any, material: str | None = None,
                 priority: int | None = None, helper: bool = False, consume: bool = True,
                 **material_kwargs: Any) -> Region:
        """base minus the union of tools."""
        return self._boolean("subtract", name, (base, *tools), material, priority, helper, consume, material_kwargs)

    def set_priority(self, region: Any, priority: int) -> None:
        """Give a region an explicit overlap priority (higher wins where regions overlap)."""
        r = self._resolve(region)
        r.priority = int(priority)
        self._log("set_priority", (r, int(priority)), {})

    # -- doping ------------------------------------------------------------- #
    def dope(self, target: Any, species: str, conc: float | None = None, *, profile: str = "uniform",
             peak: float | None = None, center: Sequence[float] | None = None,
             sigma: float | Sequence[float | None] | None = None, axis: str = "y",
             position: float | None = None, side: str = "-", type: str | None = None,
             closed: dict[str, bool] | None = None, name: str | None = None,
             semiconductors_only: bool = True, combine: str = "add") -> None:
        """Add doping to a region or a box (x0, y0, x1, y1).

        * profile="uniform": constant conc.
        * profile="gaussian": peak * exp(-0.5*((x-cx)/sx)^2 - 0.5*((y-cy)/sy)^2);
          sigma may be a scalar, (sx, sy) or (None, sy) for a 1D profile.
        * profile="erf": 0.5*peak*(1 +/- erf((coord - position)/(sqrt(2)*sigma))) along
          axis ("x" or "y"); side="-" puts the high side below/left of position.

        closed optionally marks box faces as open, e.g. {"x1": False} excludes nodes
        lying exactly on x = x1 (useful for abrupt junctions).

        combine="add" (default) superposes this doping on earlier doping statements;
        combine="replace" first clears donor and acceptor concentrations on the
        targeted nodes (implantation/epitaxy that defines the local doping).
        """
        if combine not in ("add", "replace"):
            raise DesignError("combine must be 'add' or 'replace'")
        if type is None:
            key = str(species).strip().lower()
            if key not in DOPANT_TYPES:
                raise DesignError(f"unknown dopant {species!r}; pass type='donor' or type='acceptor'")
            dtype = DOPANT_TYPES[key]
        else:
            dtype = str(type).lower()
            if dtype not in ("donor", "acceptor"):
                raise DesignError("type must be 'donor' or 'acceptor'")
        profile = str(profile).lower()
        val = conc if conc is not None else peak
        if profile != "uniform":
            val = peak if peak is not None else conc
        if val is None or val < 0:
            raise DesignError(f"{profile} doping needs a non-negative concentration/peak")
        pk = float(val)

        tname: str | None = None
        if isinstance(target, (Region, str)):
            reg = self._resolve(target)
            geom, tname = reg.geom, reg.name
            tgt: Any = reg
        else:
            t = tuple(float(v) for v in target)
            if len(t) != 4:
                raise DesignError("doping target must be a region or a box (x0, y0, x1, y1)")
            geom = _box_geom(t[0], t[1], t[2], t[3])
            tgt = t
        d: dict[str, Any] = {"target": tname, "geom": geom, "species": str(species), "type": dtype,
                             "profile": profile, "peak": pk, "closed": dict(closed or {}),
                             "semiconductors_only": bool(semiconductors_only), "name": name,
                             "combine": combine}
        kw: dict[str, Any] = {}
        if profile == "gaussian":
            if center is None or sigma is None:
                raise DesignError("gaussian doping needs center=(x, y) and sigma")
            if np.isscalar(sigma):
                sx = sy = float(sigma)  # type: ignore[arg-type]
            else:
                sx, sy = sigma  # type: ignore[misc]
                sx = None if sx is None else float(sx)
                sy = None if sy is None else float(sy)
            if (sx is not None and sx <= 0) or (sy is not None and sy <= 0):
                raise DesignError("sigma must be positive")
            d["center"] = (float(center[0]), float(center[1]))
            d["sigma"] = (sx, sy)
            kw.update(profile=profile, peak=pk, center=d["center"], sigma=d["sigma"])
        elif profile == "erf":
            if position is None or sigma is None or not np.isscalar(sigma):
                raise DesignError("erf doping needs position and a scalar sigma")
            if axis not in ("x", "y"):
                raise DesignError("axis must be 'x' or 'y'")
            if float(sigma) <= 0:  # type: ignore[arg-type]
                raise DesignError("sigma must be positive")
            d.update(axis=axis, position=float(position), sigma=float(sigma), side=str(side))  # type: ignore[arg-type]
            kw.update(profile=profile, peak=pk, position=float(position), sigma=float(sigma))  # type: ignore[arg-type]
            if axis != "y":
                kw["axis"] = axis
            if side != "-":
                kw["side"] = side
        elif profile == "uniform":
            kw["conc"] = pk
        else:
            raise DesignError(f"unknown doping profile {profile!r} (uniform, gaussian, erf)")
        if type is not None:
            kw["type"] = type
        if closed:
            kw["closed"] = dict(closed)
        if name is not None:
            kw["name"] = name
        if not semiconductors_only:
            kw["semiconductors_only"] = False
        if combine != "add":
            kw["combine"] = combine
        self._dopings.append(d)
        self._log("dope", (tgt, str(species)), kw)

    # -- contacts ----------------------------------------------------------- #
    def contact(self, name: str, *, on: Any = None, at: Sequence[float] | None = None, side: str | None = None,
                span: Sequence[float] | None = None, kind: str = "ohmic", workfunction: float | None = None,
                workfunction_shift: float = 0.0, barrier: float | None = None,
                schottky_blocking: bool = True) -> None:
        """Place an electrode.

        * side="left"|"right"|"top"|"bottom": outer boundary of the structure,
          optionally limited to span=(a, b) along that side.
        * at=(x0, y0, x1, y1): nodes inside the box that lie on a material interface
          or outer boundary (a zero-thickness box selects a line).
        * on=region: boundary nodes of that region (e.g. a gate electrode on oxide).

        workfunction is the metal work function [eV] (Schottky gates);
        workfunction_shift is the MOS gate work-function difference [V].
        """
        if kind not in ("ohmic", "gate", "schottky"):
            raise DesignError("kind must be 'ohmic', 'gate' or 'schottky'")
        if sum(v is not None for v in (on, at, side)) != 1:
            raise DesignError(f"contact {name!r}: specify exactly one of on=, at=, side=")
        if name in [c["name"] for c in self._contacts]:
            raise DesignError(f"contact {name!r} already defined")
        c: dict[str, Any] = {"name": str(name), "kind": kind, "workfunction": workfunction,
                             "workfunction_shift": float(workfunction_shift), "barrier": barrier,
                             "schottky_blocking": bool(schottky_blocking)}
        kw: dict[str, Any] = {}
        if side is not None:
            if side not in ("left", "right", "top", "bottom"):
                raise DesignError("side must be left, right, top or bottom")
            c["side"] = side
            c["span"] = None if span is None else (float(span[0]), float(span[1]))
            kw["side"] = side
            if span is not None:
                kw["span"] = c["span"]
        elif at is not None:
            c["at"] = tuple(float(v) for v in at)
            if len(c["at"]) != 4:
                raise DesignError("at= must be (x0, y0, x1, y1)")
            kw["at"] = c["at"]
        else:
            r = self._resolve(on)
            c["on"] = r.name
            kw["on"] = r
        if kind != "ohmic":
            kw["kind"] = kind
        if workfunction is not None:
            kw["workfunction"] = float(workfunction)
        if workfunction_shift:
            kw["workfunction_shift"] = float(workfunction_shift)
        if barrier is not None:
            kw["barrier"] = float(barrier)
        if not schottky_blocking:
            kw["schottky_blocking"] = False
        self._contacts.append(c)
        self._log("contact", (str(name),), kw)

    # -- meshing ------------------------------------------------------------ #
    def mesh(self, max_size: float | None = None, *, max_size_x: float | None = None,
             max_size_y: float | None = None, x_lines: Iterable[float] | None = None,
             y_lines: Iterable[float] | None = None, x: Iterable[float] | None = None,
             y: Iterable[float] | None = None) -> None:
        """Set mesh controls.

        max_size is the largest allowed cell size; x_lines/y_lines force grid lines;
        x/y give the complete grid explicitly (overrides the automatic grid).
        """
        m = self._mesh
        if max_size is not None:
            m["max_size"] = float(max_size)
        if max_size_x is not None:
            m["max_size_x"] = float(max_size_x)
        if max_size_y is not None:
            m["max_size_y"] = float(max_size_y)
        xl = None if x_lines is None else [float(v) for v in x_lines]
        yl = None if y_lines is None else [float(v) for v in y_lines]
        if xl is not None:
            m["x_lines"] = sorted(set(m["x_lines"]) | set(xl))
        if yl is not None:
            m["y_lines"] = sorted(set(m["y_lines"]) | set(yl))
        xx = None if x is None else [float(v) for v in x]
        yy = None if y is None else [float(v) for v in y]
        if xx is not None:
            m["x"] = xx
        if yy is not None:
            m["y"] = yy
        self._log("mesh", (), {"max_size": max_size, "max_size_x": max_size_x, "max_size_y": max_size_y,
                               "x_lines": xl, "y_lines": yl, "x": xx, "y": yy})

    def refine(self, box: Any, max_size: float, *, max_size_x: float | None = None,
               max_size_y: float | None = None) -> None:
        """Limit the cell size inside box=(x0, y0, x1, y1) or a region."""
        if isinstance(box, (Region, str)):
            r = self._resolve(box)
            b = r.bounds
            ref: Any = r
        else:
            x0, y0, x1, y1 = (float(v) for v in box)
            b = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            ref = tuple(float(v) for v in box)
        if max_size <= 0:
            raise DesignError("max_size must be positive")
        self._mesh["refine"].append({"box": b, "hx": float(max_size_x or max_size), "hy": float(max_size_y or max_size)})
        self._log("refine", (ref, float(max_size)), {"max_size_x": max_size_x, "max_size_y": max_size_y})

    # -- advanced physics attachments (recorded too) ------------------------ #
    def bulk_trap(self, name: str, kind: str, conc: float, energy_eV: float, ref: str = "Ec",
                  regions: Sequence[Any] | None = None) -> None:
        """Steady-state SRH bulk trap, optionally limited to named regions."""
        rnames = [self._resolve(r).name for r in (regions or [])]
        self._extras["bulk_traps"].append({"name": name, "kind": kind, "conc": float(conc),
                                           "energy_eV": float(energy_eV), "ref": ref, "regions": rnames})
        self._log("bulk_trap", (name, kind, float(conc), float(energy_eV)),
                  {"ref": ref if ref != "Ec" else None, "regions": rnames or None})

    def surface_trap(self, name: str, kind: str, conc_cm2: float, energy_eV: float, *, side: str = "top",
                     span: Sequence[float] | None = None, ref: str = "Ec", inclusive: bool = True) -> None:
        """Interface/surface trap sheet on an outer side, limited to span (endpoints excluded if inclusive=False)."""
        sp = None if span is None else (float(span[0]), float(span[1]))
        self._extras["surface_traps"].append({"name": name, "kind": kind, "conc_cm2": float(conc_cm2),
                                              "energy_eV": float(energy_eV), "side": side, "span": sp, "ref": ref,
                                              "inclusive": bool(inclusive)})
        self._log("surface_trap", (name, kind, float(conc_cm2), float(energy_eV)),
                  {"side": side if side != "top" else None, "span": sp, "ref": ref if ref != "Ec" else None,
                   "inclusive": None if inclusive else False})

    def sheet_charge(self, name: str, sigma_cm2: float, *, side: str = "top",
                     span: Sequence[float] | None = None, inclusive: bool = True) -> None:
        """Fixed sheet charge [cm^-2] on an outer side, limited to span (endpoints excluded if inclusive=False)."""
        sp = None if span is None else (float(span[0]), float(span[1]))
        self._extras["sheet_charges"].append({"name": name, "sigma_cm2": float(sigma_cm2), "side": side, "span": sp,
                                              "inclusive": bool(inclusive)})
        self._log("sheet_charge", (name, float(sigma_cm2)), {"side": side if side != "top" else None, "span": sp,
                                                           "inclusive": None if inclusive else False})

    def polarization(self, enabled: bool = True, scale: float = 1.0) -> None:
        """Enable automatic interface polarization charges (nitride heterostructures)."""
        self._extras["auto_polarization"] = bool(enabled)
        self._extras["polarization_scale"] = float(scale)
        self._log("polarization", (bool(enabled),), {"scale": scale if scale != 1.0 else None})

    def channel_2deg(self, box: Sequence[float]) -> None:
        """Mark the box (x0, y0, x1, y1) as the 2DEG channel region (nitride HEMTs)."""
        self._extras["channel_2deg"] = tuple(float(v) for v in box)
        self._log("channel_2deg", (tuple(float(v) for v in box),), {})

    def region_id(self, region: Any, rid: int) -> None:
        """Assign an explicit mesh region id to a region (advanced)."""
        r = self._resolve(region)
        self._extras["region_ids"][r.name] = int(rid)
        self._log("region_id", (r, int(rid)), {})

    # -- grid generation ---------------------------------------------------- #
    def _u2cm(self) -> float:
        return _UNIT_TO_UM[self.units] * 1e-4

    def _physical_regions(self) -> list[Region]:
        return [self.regions[n] for n in self._order if self.regions[n].alive]

    def _domain(self) -> tuple[float, float, float, float]:
        regs = self._physical_regions()
        if not regs:
            raise GeometryError("structure has no regions")
        bs = [r.bounds for r in regs]
        return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))

    @staticmethod
    def _fill_axis(lines: list[float], hmax: float | None, refinements: list[tuple[float, float, float]],
                   tol: float) -> np.ndarray:
        pts = np.asarray(sorted(lines), dtype=float)
        keep = np.ones(pts.size, dtype=bool)
        keep[1:] = np.diff(pts) > tol
        pts = pts[keep]
        out = [float(pts[0])]
        for a, b in zip(pts[:-1], pts[1:]):
            h = hmax
            mid = 0.5 * (a + b)
            for r0, r1, hr in refinements:
                if r0 - tol <= mid <= r1 + tol:
                    h = hr if h is None else min(h, hr)
            n = 1 if h is None else max(1, int(math.ceil((b - a) / h - 1e-9)))
            out.extend(np.linspace(a, b, n + 1)[1:].tolist())
        return np.asarray(out)

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the mesh grid lines (x, y) in structure units."""
        X0, Y0, X1, Y1 = self._domain()
        m = self._mesh
        if m["x"] is not None and m["y"] is not None:
            return np.asarray(m["x"], float), np.asarray(m["y"], float)
        tol = 1e-9 * max(X1 - X0, Y1 - Y0)
        xl = [X0, X1] + list(m["x_lines"])
        yl = [Y0, Y1] + list(m["y_lines"])
        for r in self._physical_regions():
            for p, q in r.geom.edges():
                slanted = abs(p[0] - q[0]) > tol and abs(p[1] - q[1]) > tol
                if abs(p[0] - q[0]) <= tol or slanted:
                    xl.append(float(p[0]))
                if abs(p[1] - q[1]) <= tol or slanted:
                    yl.append(float(p[1]))
        for d in self._dopings:
            if d["target"] is None:
                bx0, by0, bx1, by1 = d["geom"].bounds()
                xl.extend([bx0, bx1])
                yl.extend([by0, by1])
            if d["profile"] == "erf":
                (xl if d["axis"] == "x" else yl).append(d["position"])
        for c in self._contacts:
            if "at" in c:
                xl.extend([c["at"][0], c["at"][2]])
                yl.extend([c["at"][1], c["at"][3]])
            if c.get("span") is not None:
                (yl if c["side"] in ("left", "right") else xl).extend(c["span"])
        for rf in m["refine"]:
            xl.extend([rf["box"][0], rf["box"][2]])
            yl.extend([rf["box"][1], rf["box"][3]])
        xl = [min(max(t, X0), X1) for t in xl]
        yl = [min(max(t, Y0), Y1) for t in yl]
        hx = m["max_size_x"] or m["max_size"]
        hy = m["max_size_y"] or m["max_size"]
        if hx is None:
            hx = (X1 - X0) / 40.0
        if hy is None:
            hy = (Y1 - Y0) / 40.0
        rx = [(rf["box"][0], rf["box"][2], rf["hx"]) for rf in m["refine"]]
        ry = [(rf["box"][1], rf["box"][3], rf["hy"]) for rf in m["refine"]]
        gx = np.asarray(m["x"], float) if m["x"] is not None else self._fill_axis(xl, hx, rx, tol)
        gy = np.asarray(m["y"], float) if m["y"] is not None else self._fill_axis(yl, hy, ry, tol)
        return gx, gy

    # -- compilation -------------------------------------------------------- #
    def build(self, check: bool = True) -> Mesh2D:
        """Compile the design into a Mesh2D for the 2D solver."""
        if self._mesh_cache is not None and check:
            return self._mesh_cache
        self.warnings = []
        regs = self._physical_regions()
        gx, gy = self.grid()
        nx, ny = gx.size, gy.size
        if nx < 2 or ny < 2:
            raise GeometryError("mesh needs at least 2 lines per axis")
        f = self._u2cm()
        tol = 1e-9 * max(gx[-1] - gx[0], gy[-1] - gy[0])
        CX, CY = np.meshgrid(0.5 * (gx[:-1] + gx[1:]), 0.5 * (gy[:-1] + gy[1:]))
        XN, YN = np.meshgrid(gx, gy)

        owner = np.full(CX.shape, -1, dtype=np.int64)
        prio = np.full(CX.shape, -np.inf)
        conflicts: set[str] = set()
        for k, r in enumerate(regs):
            mk = r.geom.contains(CX, CY)
            if not mk.any():
                self.warnings.append(f"region {r.name!r} covers no mesh cell (mesh too coarse?)")
            p = -np.inf if r.priority is None else float(r.priority)
            ov = mk & (owner >= 0)
            for j in np.unique(owner[ov]):
                other = regs[int(j)]
                if r.priority is None or other.priority is None or r.priority == other.priority:
                    conflicts.add(" and ".join(sorted([repr(other.name), repr(r.name)])))
            take = mk & ((owner < 0) | (p > prio))
            owner[take] = k
            prio[take] = p
        if conflicts and check:
            raise GeometryError("overlapping regions without distinct explicit priority: " + ", ".join(sorted(conflicts))
                                + ". Give the regions priority=... (higher wins).")
        uncovered = owner < 0
        if uncovered.any() and self.background is None and check:
            raise GeometryError(f"{float(uncovered.mean()):.1%} of the bounding box is not covered by any region; "
                                "add a region or set background='...'")

        cell_region = np.zeros(CX.shape, dtype=np.int32)
        mats: dict[int, Material] = {}
        explicit = self._extras["region_ids"]
        used_ids: set[int] = set(explicit.values())
        key_to_id: dict[tuple, int] = {}
        next_id = 1

        def fresh_id() -> int:
            nonlocal next_id
            while next_id in used_ids:
                next_id += 1
            used_ids.add(next_id)
            return next_id

        name_to_ids: dict[str, int] = {}
        for k, r in enumerate(regs):
            sel = owner == k
            matname = r.material or "Si"
            if r.name in explicit:
                rid = int(explicit[r.name])
            else:
                key = (matname.strip().lower(), tuple(sorted(r.material_kwargs.items())))
                if key not in key_to_id:
                    key_to_id[key] = fresh_id()
                rid = key_to_id[key]
            name_to_ids[r.name] = rid
            if sel.any():
                cell_region[sel] = rid
                mats[rid] = self._check_material(matname, r.material_kwargs)
        if uncovered.any():
            bg = self.background or "SiO2"
            rid = fresh_id()
            cell_region[uncovered] = rid
            mats[rid] = self._check_material(bg, {})

        semi_ids = [rid for rid, mm in mats.items() if mm.is_semiconductor]
        cell_semi = np.isin(cell_region, semi_ids)
        node_semi = np.zeros((ny, nx), dtype=bool)
        node_semi[:-1, :-1] |= cell_semi
        node_semi[:-1, 1:] |= cell_semi
        node_semi[1:, :-1] |= cell_semi
        node_semi[1:, 1:] |= cell_semi

        Nd = np.zeros((ny, nx))
        Na = np.zeros((ny, nx))
        for d in self._dopings:
            if d["target"] is not None:
                reg = self.regions.get(d["target"])
                if reg is None:
                    raise DesignError(f"doping target region {d['target']!r} no longer exists")
                mk = _geom_covers_nodes(reg.geom, XN, YN, tol)
            else:
                x0, y0, x1, y1 = d["geom"].bounds()
                cl = d["closed"]
                lo_x = (XN >= x0 - tol) if cl.get("x0", True) else (XN > x0 + tol)
                hi_x = (XN <= x1 + tol) if cl.get("x1", True) else (XN < x1 - tol)
                lo_y = (YN >= y0 - tol) if cl.get("y0", True) else (YN > y0 + tol)
                hi_y = (YN <= y1 + tol) if cl.get("y1", True) else (YN < y1 - tol)
                mk = lo_x & hi_x & lo_y & hi_y
            if d["semiconductors_only"]:
                mk = mk & node_semi
            if d.get("combine", "add") == "replace":
                Nd[mk] = 0.0
                Na[mk] = 0.0
            vals = np.where(mk, _profile_values(d, XN, YN), 0.0)
            if d["type"] == "donor":
                Nd += vals
            else:
                Na += vals

        mats = dict(sorted(mats.items()))  # deterministic order (solver results can depend on it)
        mesh = Mesh2D(
            x=gx * f, y=gy * f, cell_region=cell_region, net_doping=Nd - Na, total_doping=Nd + Na,
            contacts={}, width=self.width, region_materials=mats, Nd=Nd, Na=Na,
        )

        iface = self._interface_nodes(cell_region)
        for c in self._contacts:
            sel = self._contact_nodes(c, gx, gy, iface, tol)
            if not sel.any():
                raise DesignError(f"contact {c['name']!r} selects no mesh node on an interface or boundary")
            if c["kind"] == "ohmic":
                if not (sel & node_semi).any():
                    raise DesignError(f"ohmic contact {c['name']!r} does not touch a semiconductor")
            elif not (sel & self._node_touches_material(cell_region)).any():
                raise DesignError(f"contact {c['name']!r} does not touch any region")
            iys, ixs = np.where(sel)
            mesh.contacts[c["name"]] = Contact(
                name=c["name"], kind=c["kind"], node_indices=(iys * nx + ixs).astype(np.int64),
                workfunction_shift=float(c["workfunction_shift"]),
                barrier_height_eV=c["barrier"],
                workfunction_eV=None if c["workfunction"] is None else float(c["workfunction"]),
                schottky_blocking=bool(c["schottky_blocking"]),
            )

        ex = self._extras
        for t in ex["bulk_traps"]:
            ids = tuple(sorted({name_to_ids[rn] for rn in t["regions"] if rn in name_to_ids}))
            mesh.bulk_traps.append(BulkTrap(name=t["name"], kind=t["kind"], conc=t["conc"], energy_eV=t["energy_eV"],
                                            ref=t["ref"], region_ids=ids))
        for t in ex["surface_traps"]:
            nodes, lens = self._side_nodes(t["side"], t["span"], gx, gy, f, tol, t.get("inclusive", True))
            mesh.surface_traps.append(SurfaceTrap(name=t["name"], kind=t["kind"], conc_cm2=t["conc_cm2"],
                                                  energy_eV=t["energy_eV"], node_indices=nodes,
                                                  edge_lengths_cm=lens, ref=t["ref"]))
        for t in ex["sheet_charges"]:
            nodes, lens = self._side_nodes(t["side"], t["span"], gx, gy, f, tol, t.get("inclusive", True))
            mesh.sheet_charges.append(SheetCharge(name=t["name"], sigma_cm2=t["sigma_cm2"], node_indices=nodes,
                                                  edge_lengths_cm=lens))
        mesh.auto_polarization = bool(ex["auto_polarization"])
        mesh.polarization_scale = float(ex["polarization_scale"])
        if ex["channel_2deg"] is not None:
            x0, y0, x1, y1 = ex["channel_2deg"]
            mesh.channel_2deg_mask = ((XN >= x0 - tol) & (XN <= x1 + tol) & (YN >= y0 - tol) & (YN <= y1 + tol)
                                      & (XN > x0) & (XN < x1))
        # Legacy Si/SiO2 meshes carry no explicit material table and no separate Nd/Na;
        # emit the same representation so the solver takes the identical path.
        legacy = all(mm.name in ("Silicon", "SiO2") for mm in mats.values()) and \
            all((rid == 1 and mats[rid].name == "Silicon") or (rid == 2 and mats[rid].name == "SiO2")
                for rid in mats)
        if legacy and not ex["bulk_traps"] and not ex["surface_traps"] and not ex["sheet_charges"]:
            mesh.region_materials = {}
            mesh.Nd = None
            mesh.Na = None
        if check:
            self._mesh_cache = mesh
        return mesh

    @staticmethod
    def _interface_nodes(cell_region: np.ndarray) -> np.ndarray:
        ny1, nx1 = cell_region.shape
        ny, nx = ny1 + 1, nx1 + 1
        iface = np.zeros((ny, nx), dtype=bool)
        iface[0, :] = iface[-1, :] = True
        iface[:, 0] = iface[:, -1] = True
        diff_x = cell_region[:, 1:] != cell_region[:, :-1]
        iface[:-1, 1:-1] |= diff_x
        iface[1:, 1:-1] |= diff_x
        diff_y = cell_region[1:, :] != cell_region[:-1, :]
        iface[1:-1, :-1] |= diff_y
        iface[1:-1, 1:] |= diff_y
        d1 = cell_region[1:, 1:] != cell_region[:-1, :-1]
        d2 = cell_region[1:, :-1] != cell_region[:-1, 1:]
        iface[1:-1, 1:-1] |= d1 | d2
        return iface

    @staticmethod
    def _node_touches_material(cell_region: np.ndarray) -> np.ndarray:
        ny1, nx1 = cell_region.shape
        return np.ones((ny1 + 1, nx1 + 1), dtype=bool)

    def _contact_nodes(self, c: dict[str, Any], gx: np.ndarray, gy: np.ndarray, iface: np.ndarray,
                       tol: float) -> np.ndarray:
        nx, ny = gx.size, gy.size
        XN, YN = np.meshgrid(gx, gy)
        if "side" in c:
            s = c["side"]
            sel = {"left": XN == gx[0], "right": XN == gx[-1], "bottom": YN == gy[0], "top": YN == gy[-1]}[s]
            sel = np.broadcast_to(sel, (ny, nx)).copy()
            if c.get("span") is not None:
                a, b = sorted(c["span"])
                coord = YN if s in ("left", "right") else XN
                sel &= (coord >= a - tol) & (coord <= b + tol)
            return sel
        if "at" in c:
            x0, y0, x1, y1 = c["at"]
            xa, xb = sorted((x0, x1))
            ya, yb = sorted((y0, y1))
            inbox = (XN >= xa - tol) & (XN <= xb + tol) & (YN >= ya - tol) & (YN <= yb + tol)
            return inbox & iface
        reg = self.regions[c["on"]]
        if not reg.alive:
            raise DesignError(f"contact {c['name']!r} refers to consumed region {reg.name!r}")
        bnd = _near_boundary(reg.geom, XN, YN, 10 * tol)
        outer = (XN == gx[0]) | (XN == gx[-1]) | (YN == gy[0]) | (YN == gy[-1])
        if (bnd & outer).any():
            return bnd & outer  # exposed electrode surface of the region
        return bnd & iface

    @staticmethod
    def _side_nodes(side: str, span: tuple[float, float] | None, gx: np.ndarray, gy: np.ndarray, f: float,
                    tol: float, inclusive: bool = True) -> tuple[np.ndarray, np.ndarray]:
        nx, ny = gx.size, gy.size
        if side in ("top", "bottom"):
            iy = ny - 1 if side == "top" else 0
            idx_all = np.arange(nx)
            coords_all = gx
            nodes_of = lambda ii: (iy * nx + ii).astype(np.int64)
        else:
            ix = 0 if side == "left" else nx - 1
            idx_all = np.arange(ny)
            coords_all = gy
            nodes_of = lambda ii: (ii * nx + ix).astype(np.int64)
        if span is not None:
            a, b = sorted(span)
            if inclusive:
                idx_all = idx_all[(coords_all >= a - tol) & (coords_all <= b + tol)]
            else:
                idx_all = idx_all[(coords_all > a + tol) & (coords_all < b - tol)]
        coords = coords_all * f
        iset = set(int(i) for i in idx_all)
        lens = np.zeros(idx_all.size)
        for j, i in enumerate(idx_all):
            i = int(i)
            if i > 0 and (i - 1) in iset:
                lens[j] += 0.5 * (coords[i] - coords[i - 1])
            if i < coords.size - 1 and (i + 1) in iset:
                lens[j] += 0.5 * (coords[i + 1] - coords[i])
        return nodes_of(idx_all), lens

    # -- device ------------------------------------------------------------- #
    def to_device(self, models: dict[str, Any] | Sequence[str] | None = None, device_type: str | None = None,
                  config: Any = None, **model_kwargs: Any) -> Any:
        """Build an simtcad.api.Device from this structure.

        models may be a dict ({"mobility": "caughey_thomas", "statistics": "fermi"})
        or a list of flags (["srh", "auger", "fermi"]).
        """
        from simtcad.api import Device
        dev = Device.from_mesh(self.build(), device_type=device_type or self.name, config=config)
        opts: dict[str, Any] = {}
        if isinstance(models, dict):
            opts.update(models)
        elif models:
            for mname in models:
                if mname in ("fermi", "boltzmann"):
                    opts["statistics"] = mname
                elif mname == "srh":
                    opts["srh"] = True
                elif mname == "auger":
                    opts["auger"] = True
                else:
                    opts["mobility"] = mname
        opts.update(model_kwargs)
        if opts:
            dev.set_models(**opts)
        dev._design = self  # type: ignore[attr-defined]
        return dev

    # -- plotting ----------------------------------------------------------- #
    def plot(self, what: str = "materials", out: str | Path | None = None, *, doping: str = "net",
             log: bool = True, ax: Any = None) -> Any:
        """Plot materials, doping (net or abs) or the mesh to a 300 DPI IEEE-style PNG."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap, LogNorm, SymLogNorm
        from matplotlib.patches import Patch
        from simtcad.viz.plotter import apply_ieee_style

        mesh = self.build()
        f = self._u2cm()
        xu, yu = mesh.x / f, mesh.y / f
        apply_ieee_style()
        own_fig = ax is None
        if own_fig:
            fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=300)
        else:
            fig = ax.figure
        if what == "materials":
            ids = sorted(int(v) for v in np.unique(mesh.cell_region))
            lut = {rid: i for i, rid in enumerate(ids)}
            img = np.vectorize(lut.get)(mesh.cell_region)
            base = plt.get_cmap("tab20").colors
            cmap = ListedColormap([base[i % len(base)] for i in range(len(ids))])
            ax.pcolormesh(xu, yu, img, cmap=cmap, vmin=-0.5, vmax=len(ids) - 0.5, shading="flat")
            handles = []
            eff = mesh.effective_region_materials()
            seen: dict[str, int] = {}
            for rid in ids:
                mm = mesh.region_materials.get(rid) or eff.get(rid)
                label = str(mm.name if mm else rid)
                seen[label] = seen.get(label, 0) + 1
                if seen[label] > 1:
                    label = f"{label} ({seen[label]})"
                handles.append(Patch(facecolor=cmap(lut[rid]), label=label))
            ax.legend(handles=handles, loc="upper right", fontsize=6, framealpha=0.8)
            for cname, c in mesh.contacts.items():
                ix = c.node_indices % mesh.nx
                iy = c.node_indices // mesh.nx
                ax.plot(xu[ix], yu[iy], "k.", ms=2)
                ax.annotate(cname, (float(xu[ix].mean()), float(yu[iy].mean())), fontsize=6, ha="center",
                            va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
        elif what == "doping":
            Nd = mesh.Nd if mesh.Nd is not None else np.clip(mesh.net_doping, 0, None)
            Na = mesh.Na if mesh.Na is not None else np.clip(-mesh.net_doping, 0, None)
            if doping == "abs":
                z = Nd + Na
                pos = z[z > 0]
                norm = LogNorm(vmin=max(1e10, float(pos.min()) if pos.size else 1e10), vmax=max(float(z.max()), 1e11))
                im = ax.pcolormesh(xu, yu, np.where(z > 0, z, np.nan), norm=norm, cmap="viridis", shading="nearest")
                fig.colorbar(im, ax=ax, label=r"$N_D + N_A$ (cm$^{-3}$)")
            else:
                z = Nd - Na
                vmax = max(float(np.abs(z).max()), 1e11)
                norm = SymLogNorm(linthresh=1e14, vmin=-vmax, vmax=vmax) if log else None
                im = ax.pcolormesh(xu, yu, z, norm=norm, cmap="RdBu_r", shading="nearest")
                fig.colorbar(im, ax=ax, label=r"$N_D - N_A$ (cm$^{-3}$)")
        elif what == "mesh":
            for xv in xu:
                ax.plot([xv, xv], [yu[0], yu[-1]], color="0.4", lw=0.2)
            for yv in yu:
                ax.plot([xu[0], xu[-1]], [yv, yv], color="0.4", lw=0.2)
            for r in self._physical_regions():
                for p, q in r.geom.edges():
                    ax.plot([p[0], q[0]], [p[1], q[1]], lw=0.8)
        else:
            raise DesignError("what must be 'materials', 'doping' or 'mesh'")
        ax.set_xlabel(f"x ({self.units})")
        ax.set_ylabel(f"y ({self.units})")
        ax.set_title(f"{self.name}: {what}")
        if out is None and own_fig:
            out = f"{self.name}_{what}.png"
        if out is not None:
            outp = Path(out)
            outp.parent.mkdir(parents=True, exist_ok=True)
            fig.tight_layout()
            fig.savefig(outp, dpi=300)
            if own_fig:
                plt.close(fig)
            return outp
        return ax

    # -- script / serialization -------------------------------------------- #
    def _render_ops(self) -> list[str]:
        used: set[str] = set()
        names: dict[str, str] = {}
        for op in self._ops:
            if op.returns_region and op.result is not None and op.result not in names:
                names[op.result] = _ident(op.result, used)
        lines: list[str] = []
        for op in self._ops:
            parts = [_srcref(a, names) for a in op.args]
            parts += [f"{k}={_srcref(v, names)}" for k, v in op.kwargs.items()]
            call = f"s.{op.method}({', '.join(parts)})"
            if op.returns_region and op.result is not None:
                call = f"{names[op.result]} = {call}"
            lines.append(call)
        return lines

    def to_script(self, path: str | Path | None = None, module: str = "simtcad") -> str:
        """Return (and optionally write) a Python script that rebuilds this structure."""
        head = [f'"""Structure {self.name!r} generated by {module}.design (operation log)."""',
                f"import {module} as ot", "",
                f"s = ot.Structure2D(name={self.name!r}, units={self.units!r}"
                + (f", width={self.width!r}" if self.width != 1.0 else "")
                + (f", background={self.background!r}" if self.background is not None else "") + ")"]
        text = "\n".join(head + self._render_ops()) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_dict(self) -> dict[str, Any]:
        return {"format": _FMT, "version": _VERSION, "name": self.name, "units": self.units,
                "width": self.width, "background": self.background,
                "operations": [op.to_dict() for op in self._ops]}

    def save(self, path: str | Path) -> Path:
        """Save the operation log as JSON (.ots)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Structure2D":
        if d.get("format") != _FMT:
            raise DesignError("not a SimTCAD structure file")
        s = cls(name=d["name"], units=d.get("units", "um"), width=d.get("width", 1.0),
                background=d.get("background"))
        for op in d["operations"]:
            args = [_deref(a, s) for a in op["args"]]
            kwargs = {k: _deref(v, s) for k, v in op["kwargs"].items()}
            getattr(s, op["method"])(*args, **kwargs)
        return s

    @classmethod
    def load(cls, path: str | Path) -> "Structure2D":
        """Load a structure saved with save() by replaying its operations."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_script(cls, path: str | Path) -> "Structure2D":
        """Execute a script written by to_script() and return its structure s."""
        ns: dict[str, Any] = {"__name__": "__simtcad_design__"}
        exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), ns)
        return ns["s"]


def _deref(v: Any, s: Structure2D) -> Any:
    if isinstance(v, dict) and "$region" in v:
        return s.regions[v["$region"]]
    if isinstance(v, list):
        return [_deref(x, s) for x in v]
    return v
