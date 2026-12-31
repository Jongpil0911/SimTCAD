"""GaN HEMT geometry generalization: polygon masks, passivation, field plates, recessed gate.

Phase 3-A of the SimTCAD roadmap: structured tensor-product grid + region masks.
A base HEMT mesh (e.g. from build_gan_hemt_dmode_2d) is extended above the semiconductor
surface with a dielectric (passivation) stack; metal field plates are rasterized as
equipotential node sets tied to an existing terminal (gate or source); a gate recess
replaces the top part of the barrier under the gate by gate metal.

Metal electrostatic potential convention (psi = electrostatic potential, electron energy
= Ec0 - psi): a metal with work function Phi_M at terminal bias V is at
    psi_metal = chi_ref + Eg_ref/2 - Phi_M + V,
which is exactly what the Schottky gate Dirichlet condition imposes. Ohmic terminals
(source) impose the semiconductor potential of the contact node; a plate tied to an
ohmic terminal is therefore held at psi_contact(equilibrium) + V.

Clean-room: only published device descriptions are used; no commercial TCAD code or manuals.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from simtcad.geom.masks import Polygon, insert_lines, rasterize, refine_near, regrid_mesh, node_mask_of_cells
from simtcad.geom.mesh2d import Contact, Mesh2D, RegionType
from simtcad.materials import Material, sin_material, sio2_material

REGION_PASSIVATION = 20
REGION_METAL = 21
REGION_AIR = 22

UM = 1.0e-4  # um -> cm
NM = 1.0e-7  # nm -> cm


def dielectric_material(name: str, eps_rel: float | None = None) -> Material:
    key = str(name).lower().replace("3", "").replace("_", "")
    if key in ("sin", "sinx", "si3n4", "nitride"):
        m = sin_material()
    elif key in ("sio2", "sio", "oxide"):
        m = sio2_material()
    elif key in ("air", "vacuum"):
        m = Material(name="Air", is_semiconductor=False, eps_rel=1.0, Eg=0.0, chi=0.0, Nc=1.0, Nv=1.0, ni=0.0)
    elif key in ("aln",):
        from simtcad.materials import aln_material
        m = aln_material()
        m = replace(m, is_semiconductor=False)
    else:
        raise ValueError(f"Unknown dielectric {name!r}")
    if eps_rel is not None:
        m = replace(m, eps_rel=float(eps_rel))
    return m


def metal_material() -> Material:
    return Material(name="Metal", is_semiconductor=False, eps_rel=1.0, Eg=0.0, chi=0.0, Nc=1.0, Nv=1.0, ni=0.0)


@dataclass
class PassivationSpec:
    material: str = "SiN"
    thickness_nm: float = 100.0
    y_bottom_nm: float = 0.0  # bottom offset above semiconductor top surface (for stacked dielectrics)
    eps_rel: float | None = None
    x0_um: float | None = None  # lateral extent (default: whole surface)
    x1_um: float | None = None


@dataclass
class FieldPlateSpec:
    """Metal field plate.

    connect: "gate" | "source" | "drain" | "none" (floating not supported -> error).
    x_start_um / x_end_um: lateral extent of the plate metal (absolute coordinates).
      If omitted for a gate plate, the plate starts at the gate drain-side edge and extends
      length_um toward the drain (plus overlap_um back over the gate).
    dielectric_nm: distance from the semiconductor top surface to the bottom of the plate.
    thickness_nm: plate metal thickness.
    """

    name: str = "gfp"
    connect: str = "gate"
    length_um: float = 1.0
    dielectric_nm: float = 100.0
    thickness_nm: float = 100.0
    x_start_um: float | None = None
    x_end_um: float | None = None
    overlap_um: float = 0.0
    side: str = "drain"  # for gate plates: extension toward "drain" or "source"


@dataclass
class RecessSpec:
    depth_nm: float = 0.0
    x0_um: float | None = None  # default: gate footprint
    x1_um: float | None = None


@dataclass
class PolygonSpec:
    name: str
    material: str
    points_um: list
    connect: str | None = None


@dataclass
class GeometrySpec:
    passivations: list[PassivationSpec] = field(default_factory=list)
    field_plates: list[FieldPlateSpec] = field(default_factory=list)
    recesses: list[RecessSpec] = field(default_factory=list)
    polygons: list[PolygonSpec] = field(default_factory=list)
    top_margin_nm: float = 200.0
    edge_refine_nm: float | None = None  # min spacing near plate edges / corners
    mesh_scale: float = 1.0  # >1 refines the base grid (inserted mid lines)

    def is_empty(self) -> bool:
        return not (self.passivations or self.field_plates or self.recesses or self.polygons)


def _gate_extent(mesh: Mesh2D) -> tuple[float, float, float]:
    g = mesh.contacts.get("gate")
    if g is None or g.node_indices.size == 0:
        raise ValueError("base mesh has no gate contact")
    ix = g.node_indices % mesh.nx
    iy = g.node_indices // mesh.nx
    return float(mesh.x[ix].min()), float(mesh.x[ix].max()), float(mesh.y[iy].max())


def _refine_uniform(c: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 1.0:
        return c
    out = [c[0]]
    for a, b in zip(c[:-1], c[1:]):
        k = int(np.ceil(scale))
        out.extend(np.linspace(a, b, k + 1)[1:])
    return np.array(out)


def apply_gan_geometry(base: Mesh2D, spec: GeometrySpec) -> tuple[Mesh2D, dict[str, Any]]:
    """Return a new mesh with passivation / field plates / recess / polygons applied."""
    info: dict[str, Any] = {"plates": {}, "recess": []}
    if spec.is_empty():
        return base, info

    xg0, xg1, y_gate = _gate_extent(base)
    y_surf = float(base.y[-1])
    L = float(base.x[-1])

    # ---------------- vertical stack ----------------
    top_diel = 0.0
    for p in spec.passivations:
        top_diel = max(top_diel, p.y_bottom_nm + p.thickness_nm)
    plates_geom = []
    for fp in spec.field_plates:
        if fp.connect == "none":
            raise ValueError("floating field plates are not supported")
        if fp.x_start_um is not None and fp.x_end_um is not None:
            xa, xb = sorted((fp.x_start_um * UM, fp.x_end_um * UM))
        elif fp.connect == "gate":
            if fp.side == "drain":
                xa, xb = xg1 - fp.overlap_um * UM, xg1 + fp.length_um * UM
            else:
                xa, xb = xg0 - fp.length_um * UM, xg0 + fp.overlap_um * UM
        elif fp.connect == "source":
            xa, xb = 0.0, (fp.x_end_um * UM if fp.x_end_um is not None else fp.length_um * UM)
        elif fp.connect == "drain":
            xb = L
            xa = L - fp.length_um * UM
        else:
            raise ValueError(f"field plate {fp.name}: x_start_um/x_end_um required for connect={fp.connect}")
        yb = y_surf + fp.dielectric_nm * NM
        yt = yb + fp.thickness_nm * NM
        plates_geom.append((fp, xa, xb, yb, yt))
        top_diel = max(top_diel, fp.dielectric_nm + fp.thickness_nm)
    for pg in spec.polygons:
        top_diel = max(top_diel, max(pt[1] for pt in pg.points_um) * UM / NM - y_surf / NM)

    has_top = bool(spec.passivations or spec.field_plates or spec.polygons)
    x = _refine_uniform(base.x, spec.mesh_scale)
    y = _refine_uniform(base.y, spec.mesh_scale)
    if has_top:
        y_top = y_surf + (top_diel + spec.top_margin_nm) * NM
        # dielectric mesh: fine near surface, coarser upward
        levels = {y_surf}
        for p in spec.passivations:
            if p.y_bottom_nm > 0.0:
                levels.add(y_surf + p.y_bottom_nm * NM)
            levels.add(y_surf + (p.y_bottom_nm + p.thickness_nm) * NM)
        for _, _, _, yb, yt in plates_geom:
            levels.update([yb, yt])
        for r in spec.recesses:
            levels.add(y_surf - r.depth_nm * NM)
        lv = sorted(v for v in levels if v >= y_surf - 1e-12)
        lv.append(y_top)
        ys = [y_surf]
        for a, b in zip(lv[:-1], lv[1:]):
            if b - a < 1e-12:
                continue
            n = max(3, int(np.ceil((b - a) / (25.0 * NM))) + 1)
            ys.extend(np.linspace(a, b, n)[1:])
        y = np.concatenate([y, np.array(ys[1:])])
    else:
        for r in spec.recesses:
            y = insert_lines(y, [y_surf - r.depth_nm * NM])

    # ---------------- lateral lines at polygon vertices ----------------
    xs_add = [xg0, xg1]
    for p in spec.passivations:
        if p.x0_um is not None:
            xs_add.append(p.x0_um * UM)
        if p.x1_um is not None:
            xs_add.append(p.x1_um * UM)
    for _, xa, xb, _, _ in plates_geom:
        xs_add.extend([xa, xb])
    for r in spec.recesses:
        if r.x0_um is not None:
            xs_add.append(r.x0_um * UM)
        if r.x1_um is not None:
            xs_add.append(r.x1_um * UM)
    for pg in spec.polygons:
        xs_add.extend([pt[0] * UM for pt in pg.points_um])
        y = insert_lines(y, [pt[1] * UM for pt in pg.points_um])
    x = insert_lines(x, xs_add)
    if spec.edge_refine_nm:
        hmin = spec.edge_refine_nm * NM
        x = refine_near(x, xs_add, hmin, 20 * hmin)
        yedges = [y_surf]
        for _, _, _, yb, yt in plates_geom:
            yedges.extend([yb, yt])
        y = refine_near(y, yedges, hmin, 20 * hmin)

    mesh = regrid_mesh(base, x, y)
    nx, ny = mesh.nx, mesh.ny
    mats = mesh.region_materials
    if not mats:
        mats = mesh.effective_region_materials()
        mesh.region_materials = mats

    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    XC, YC = np.meshgrid(xc, yc)

    # ---------------- passivation ----------------
    above = YC > y_surf + 1e-12
    if has_top:
        # default above-surface medium: air, replaced by passivation where specified
        mats[REGION_AIR] = dielectric_material("air")
        mesh.cell_region[above] = REGION_AIR
        for i, p in enumerate(spec.passivations):
            rid = REGION_PASSIVATION + 10 * i
            mats[rid] = dielectric_material(p.material, p.eps_rel)
            x0 = 0.0 if p.x0_um is None else p.x0_um * UM
            x1 = L if p.x1_um is None else p.x1_um * UM
            yb_p = y_surf + p.y_bottom_nm * NM
            yt_p = yb_p + p.thickness_nm * NM
            sel = above & (YC >= yb_p - 1e-12) & (YC < yt_p + 1e-12) & (XC > x0) & (XC < x1)
            mesh.cell_region[sel] = rid
        # dielectric between plates: if several passivations, later ones overwrite earlier ones

    metal_nodes: dict[str, np.ndarray] = {}

    def add_metal(label: str, cell_mask: np.ndarray) -> None:
        mesh.cell_region[cell_mask] = REGION_METAL
        nm = node_mask_of_cells(cell_mask).ravel()
        metal_nodes[label] = metal_nodes.get(label, np.zeros(nx * ny, dtype=bool)) | nm

    if has_top or spec.recesses:
        mats[REGION_METAL] = metal_material()

    # ---------------- recess ----------------
    gate_metal_cols = np.zeros_like(XC, dtype=bool)
    for r in spec.recesses:
        if r.depth_nm <= 0:
            continue
        rx0 = xg0 if r.x0_um is None else r.x0_um * UM
        rx1 = xg1 if r.x1_um is None else r.x1_um * UM
        sel = (XC > rx0) & (XC < rx1) & (YC < y_surf) & (YC > y_surf - r.depth_nm * NM)
        add_metal("gate", sel)
        info["recess"].append({"depth_nm": r.depth_nm, "x0_um": rx0 / UM, "x1_um": rx1 / UM})
    # gate metallization through the dielectric stack, only up to the top of gate-connected
    # plates (a source/drain plate crossing above the gate must stay insulated from it)
    if has_top:
        g_tops = [yt for fp, _, _, _, yt in plates_geom if fp.connect == "gate"]
        if g_tops:
            gate_stack = (XC > xg0) & (XC < xg1) & above & (YC < max(g_tops) + 1e-12)
            add_metal("gate", gate_stack)

    # ---------------- field plates ----------------
    for fp, xa, xb, yb, yt in plates_geom:
        poly = Polygon.box(fp.name, xa, yb, xb, yt, material="metal")
        sel = rasterize(poly, x, y)
        add_metal(fp.connect, sel)
        info["plates"][fp.name] = {
            "connect": fp.connect, "x_start_um": xa / UM, "x_end_um": xb / UM,
            "dielectric_nm": fp.dielectric_nm, "thickness_nm": fp.thickness_nm,
        }

    # ---------------- generic polygons ----------------
    for pg in spec.polygons:
        pts = [(pt[0] * UM, pt[1] * UM) for pt in pg.points_um]
        poly = Polygon.from_points(pg.name, pts, material=pg.material)
        sel = rasterize(poly, x, y)
        if pg.material.lower() == "metal":
            if not pg.connect:
                raise ValueError(f"metal polygon {pg.name} needs connect=")
            add_metal(pg.connect, sel)
        else:
            rid = REGION_PASSIVATION + 10 * (len(spec.passivations) + len(spec.polygons)) + len(info.setdefault("polygons", []))
            mats[rid] = dielectric_material(pg.material)
            mesh.cell_region[sel] = rid
            info["polygons"].append(pg.name)

    # ---------------- contacts: tie metal nodes to terminals ----------------
    for term, nm in metal_nodes.items():
        if term not in mesh.contacts:
            raise ValueError(f"field plate connected to unknown terminal {term!r}")
        c = mesh.contacts[term]
        idx = np.union1d(c.node_indices, np.where(nm)[0]).astype(np.int64)
        if c.kind == "ohmic":
            # ohmic Dirichlet uses psi_eq_neutral at each node; metal nodes above the surface are
            # not semiconductor, so give them an explicit potential via a separate gate-kind contact
            src_psi = _ohmic_reference_psi(base, term)
            extra = np.setdiff1d(idx, c.node_indices)
            # nodes already tied to another terminal (e.g. gate metal) must not be reassigned
            others = np.zeros(nx * ny, dtype=bool)
            for oname, oc in mesh.contacts.items():
                if oname != term and oc.kind != "ohmic":
                    others[oc.node_indices] = True
            extra = extra[~others[extra]]
            mesh.contacts[term] = replace(c, node_indices=np.union1d(c.node_indices, extra).astype(np.int64))
            mesh._fp_ohmic_metal = getattr(mesh, "_fp_ohmic_metal", {})
            mesh._fp_ohmic_metal[term] = (extra, src_psi)
        else:
            mesh.contacts[term] = replace(c, node_indices=idx)
    info["n_nodes"] = int(nx * ny)
    info["nx"], info["ny"] = int(nx), int(ny)
    return mesh, info


def _ohmic_reference_psi(base: Mesh2D, term: str) -> float:
    """Equilibrium electrostatic potential imposed at an ohmic terminal."""
    from simtcad.device.solver2d import DeviceSolver2D, SolverConfig

    mob = "gan_2deg" if base.is_heterostructure() else "caughey_thomas"
    s = DeviceSolver2D(base, config=SolverConfig(mobility_model=mob))
    r = s.solve_equilibrium()
    return float(np.mean(r.psi.ravel()[base.contacts[term].node_indices]))


# --------------------------------------------------------------------------------------
# Deck syntax
# --------------------------------------------------------------------------------------
_GEOM_CMDS = {"passivation", "field_plate", "recess", "polygon", "geometry"}


def split_geometry_lines(text: str) -> tuple[str, list[tuple[str, str | None, dict]]]:
    """Separate geometry commands (passivation/field_plate/recess/polygon/geometry) from an .ots deck."""
    from simtcad.deck.parser import parse_structure_deck  # noqa: F401  (ensures parser import works)
    keep, geom = [], []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            keep.append(raw)
            continue
        head = line.split(None, 1)[0]
        if head in _GEOM_CMDS:
            geom.append(_parse_geom_line(line))
        else:
            keep.append(raw)
    return "\n".join(keep) + "\n", geom


def _parse_geom_line(line: str) -> tuple[str, str | None, dict]:
    import re
    from simtcad.deck.parser import tokenize, _Cursor

    cur = _Cursor(tokenize(line))
    cmd = cur.next(skip_newlines=False).value
    name = None
    if cur.peek(skip_newlines=False).kind == "STRING":
        name = cur.next(skip_newlines=False).value
    entry: dict[str, Any] = {}
    while cur.peek(skip_newlines=False).kind not in ("NEWLINE", "EOF"):
        key = cur.next(skip_newlines=False).value
        cur.expect("EQUALS", skip_newlines=False)
        entry[key] = cur.parse_value()
    return cmd, name, entry


def geometry_from_entries(entries: list[tuple[str, str | None, dict]]) -> GeometrySpec:
    spec = GeometrySpec()
    for cmd, name, e in entries:
        if cmd == "passivation":
            spec.passivations.append(PassivationSpec(
                material=str(e.get("material", "SiN")),
                thickness_nm=float(e.get("thickness_nm", 100.0)),
                eps_rel=(float(e["eps_rel"]) if "eps_rel" in e else None),
                x0_um=(float(e["x0_um"]) if "x0_um" in e else None),
                x1_um=(float(e["x1_um"]) if "x1_um" in e else None),
            ))
        elif cmd == "field_plate":
            spec.field_plates.append(FieldPlateSpec(
                name=name or str(e.get("name", f"fp{len(spec.field_plates)}")),
                connect=str(e.get("connect", "gate")).lower(),
                length_um=float(e.get("length_um", 1.0)),
                dielectric_nm=float(e.get("dielectric_nm", e.get("thickness_diel_nm", 100.0))),
                thickness_nm=float(e.get("thickness_nm", 100.0)),
                x_start_um=(float(e["x_start_um"]) if "x_start_um" in e else None),
                x_end_um=(float(e["x_end_um"]) if "x_end_um" in e else None),
                overlap_um=float(e.get("overlap_um", 0.0)),
                side=str(e.get("side", "drain")).lower(),
            ))
        elif cmd == "recess":
            spec.recesses.append(RecessSpec(
                depth_nm=float(e.get("depth_nm", 0.0)),
                x0_um=(float(e["x0_um"]) if "x0_um" in e else None),
                x1_um=(float(e["x1_um"]) if "x1_um" in e else None),
            ))
        elif cmd == "polygon":
            pts = e.get("points_um", e.get("points"))
            spec.polygons.append(PolygonSpec(name=name or "poly", material=str(e.get("material", "SiN")),
                                             points_um=[list(map(float, p)) for p in pts],
                                             connect=(str(e["connect"]).lower() if "connect" in e else None)))
        elif cmd == "geometry":
            if "edge_refine_nm" in e:
                spec.edge_refine_nm = float(e["edge_refine_nm"])
            if "top_margin_nm" in e:
                spec.top_margin_nm = float(e["top_margin_nm"])
            if "mesh_scale" in e:
                spec.mesh_scale = float(e["mesh_scale"])
    return spec


def geometry_from_toml(doc: dict) -> GeometrySpec:
    """Read [[passivation]], [[field_plate]], [[recess]], [[polygon]], [geometry] tables from a TOML deck."""
    entries = []
    for key in ("passivation", "field_plate", "recess", "polygon"):
        val = doc.get(key, [])
        if isinstance(val, dict):
            val = [val]
        for item in val:
            item = dict(item)
            entries.append((key, item.pop("name", None), item))
    if "geometry" in doc:
        entries.append(("geometry", None, dict(doc["geometry"])))
    return geometry_from_entries(entries)


def load_structure_with_geometry(path: str, params: dict | None = None):
    """Parse an .ots file that may contain geometry commands. Returns (StructureDeck, GeometrySpec)."""
    from pathlib import Path
    from simtcad.deck.parser import parse_structure_deck

    text = Path(path).read_text(encoding="utf-8")
    if params:
        from simtcad.deck.parser import substitute_params
        text = substitute_params(text, params)
    rest, entries = split_geometry_lines(text)
    return parse_structure_deck(rest), geometry_from_entries(entries)


def make_solver(mesh: Mesh2D, config: Any = None):
    """Create a DeviceSolver2D and bind ohmic-tied plate nodes to the terminal potential.

    Ohmic Dirichlet values are psi_eq_neutral[node] + V; nodes of a source/drain-connected
    metal plate that do not touch the semiconductor have no meaningful neutrality potential,
    so they are set to the terminal's equilibrium contact potential.
    """
    from simtcad.device.solver2d import DeviceSolver2D, SolverConfig

    if config is None:
        mob = "gan_2deg" if mesh.is_heterostructure() else "caughey_thomas"
        config = SolverConfig(mobility_model=mob)
    solver = DeviceSolver2D(mesh, config=config)
    bind_ohmic_plates(solver)
    return solver


def bind_ohmic_plates(solver: Any) -> None:
    info = getattr(solver.mesh, "_fp_ohmic_metal", None)
    if not info:
        return
    for term, (nodes, psi_ref) in info.items():
        solver.psi_eq_neutral[np.asarray(nodes, dtype=np.int64)] = float(psi_ref)
