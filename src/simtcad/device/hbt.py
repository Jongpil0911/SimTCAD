"""2D npn Si and SiGe-base bipolar transistors (HBT), Gummel analysis and analytic references.

Geometry (planar BJT/HBT cross-section): n+ subcollector at the bottom, n collector,
p base, and on top an n emitter stripe in the centre with p extrinsic-base wings on both
sides. Emitter contact: centre of the top edge; base contacts: outer parts of the top
edge on the p wings; collector: bottom edge. Side base contacts placed directly on the
intrinsic base were tried first and rejected: an ohmic contact pins the minority
electrons, so they sink electrons and give beta < 1.

Ge profiles in the base (neutral base between y_base_bot = collector side and
y_base_top = emitter side):
  * "si"         : x = 0 (Si BJT reference)
  * "box"        : constant x = x_max across the base
  * "triangular" : x = x_emit at the emitter side, x_coll at the collector side (linear)
The base is discretised into thin layers, each a separate region with its own SiGe
material (region ids >= 100).

Validation status: only the collector-current ratio of the graded 0->0.2 SiGe base
(120 nm, 24 layers, alloy mobility off, V_BE = 0.6 V, V_CB = 0) has been checked against
the analytic expression. Box profiles, other graded profiles, absolute current gain,
Gummel sweeps in general, and fT extraction are unvalidated.

References: H. Kroemer, Proc. IEEE 70, 13 (1982); D. L. Harame et al., IEEE TED 42, 455 (1995).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simtcad.geom.mesh2d import Contact, Mesh2D, RegionType, merge_grid_segments
from simtcad.materials import silicon_material
from simtcad.materials_sige import sige_material

UM = 1.0e-4


@dataclass
class HBTSpec:
    """Vertical npn profile. Lengths in um, dopings in cm^-3."""

    subcollector_um: float = 0.10
    collector_um: float = 0.30
    base_um: float = 0.06
    emitter_um: float = 0.20
    emitter_width_um: float = 1.0
    wing_um: float = 0.5
    dx_um: float = 0.05
    N_subcollector: float = 1.0e19
    N_collector: float = 2.0e17
    N_base: float = 5.0e18
    N_emitter: float = 1.0e20
    N_extrinsic_base: float | None = None   # None => same as N_base
    ge_profile: str = "si"                  # si | box | triangular
    x_ge_max: float = 0.2                   # box: constant value; triangular: collector-side value
    x_ge_emit: float = 0.0                  # triangular: emitter-side value
    n_base_layers: int = 12
    mobility_alloy: bool = True


def ge_fraction_profile(spec: HBTSpec, y_um, y_bot_um: float, y_top_um: float) -> np.ndarray:
    y = np.asarray(y_um, dtype=float)
    x = np.zeros_like(y)
    inside = (y > y_bot_um) & (y < y_top_um)
    if spec.ge_profile == "si":
        return x
    if spec.ge_profile == "box":
        x[inside] = spec.x_ge_max
    elif spec.ge_profile == "triangular":
        frac = np.clip((y_top_um - y) / (y_top_um - y_bot_um), 0.0, 1.0)  # 0 emitter side, 1 collector side
        x[inside] = spec.x_ge_emit + (spec.x_ge_max - spec.x_ge_emit) * frac[inside]
    else:
        raise ValueError(f"unknown ge_profile {spec.ge_profile!r}")
    return x


def build_hbt_2d(spec: HBTSpec | None = None) -> tuple[Mesh2D, dict]:
    s = spec or HBTSpec()
    y_sub_top = s.subcollector_um
    y_base_bot = y_sub_top + s.collector_um
    y_base_top = y_base_bot + s.base_um
    y_top = y_base_top + s.emitter_um
    ys = merge_grid_segments([
        np.linspace(0.0, y_sub_top, 5),
        np.linspace(y_sub_top, y_base_bot, 31),
        np.linspace(y_base_bot, y_base_top, s.n_base_layers + 1),
        np.linspace(y_base_top, y_top, 21),
    ]) * UM
    wing, emit, dx = s.wing_um, s.emitter_width_um, s.dx_um
    W = 2 * wing + emit
    xs = merge_grid_segments([
        np.linspace(0.0, wing, int(round(wing / dx)) + 1),
        np.linspace(wing, wing + emit, int(round(emit / dx)) + 1),
        np.linspace(wing + emit, W, int(round(wing / dx)) + 1),
    ]) * UM
    nx, ny = xs.size, ys.size
    X, Y = np.meshgrid(xs / UM, ys / UM)
    Nd = np.zeros_like(X)
    Na = np.zeros_like(X)
    Nd[Y < y_sub_top - 1e-9] = s.N_subcollector
    Nd[(Y >= y_sub_top - 1e-9) & (Y < y_base_bot - 1e-9)] = s.N_collector
    Na[(Y >= y_base_bot - 1e-9) & (Y <= y_base_top + 1e-9)] = s.N_base
    top = Y > y_base_top + 1e-9
    center = (X >= wing - 1e-9) & (X <= wing + emit + 1e-9)
    Nd[top & center] = s.N_emitter
    Na[top & ~center] = s.N_base if s.N_extrinsic_base is None else s.N_extrinsic_base

    cell = np.full((ny - 1, nx - 1), int(RegionType.SILICON), dtype=np.int32)
    rm: dict[int, object] = {}
    yc = 0.5 * (ys[:-1] + ys[1:]) / UM
    xg_cell = ge_fraction_profile(s, yc, y_base_bot, y_base_top)
    for iy, xg in enumerate(xg_cell):
        if xg < 1e-4:
            continue
        rid = 100 + iy
        rm[rid] = sige_material(round(float(xg), 5), mobility_alloy=s.mobility_alloy)
        cell[iy, :] = rid
    if rm:
        rm[int(RegionType.SILICON)] = silicon_material()

    xt = xs / UM
    itop = ny - 1
    emit_idx = np.array([itop * nx + ix for ix in range(nx) if wing + dx < xt[ix] < wing + emit - dx], dtype=np.int64)
    base_idx = np.array([itop * nx + ix for ix in range(nx)
                         if xt[ix] < wing - 0.2 + 1e-9 or xt[ix] > wing + emit + 0.2 - 1e-9], dtype=np.int64)
    coll_idx = np.arange(nx, dtype=np.int64)
    mesh = Mesh2D(
        x=xs, y=ys, cell_region=cell, net_doping=Nd - Na, total_doping=Nd + Na, width=1.0,
        contacts={
            "emitter": Contact("emitter", "ohmic", emit_idx),
            "base": Contact("base", "ohmic", base_idx),
            "collector": Contact("collector", "ohmic", coll_idx),
        },
        Nd=Nd, Na=Na, region_materials=rm,
    )
    info = dict(y_um=ys / UM, x_um=xs / UM, y_base_bot_um=y_base_bot, y_base_top_um=y_base_top,
                ge_cell=xg_cell, yc_um=yc, spec=s, emitter_area_cm=emit * UM)
    return mesh, info


def gummel_sweep(spec: HBTSpec, vbe_values, config=None, vcb: float = 0.0) -> dict:
    """Gummel plot data at fixed V_CB = vcb (collector bias = base bias + vcb, emitter = 0)."""
    from simtcad.device.solver2d import DeviceSolver2D, SolverConfig

    mesh, info = build_hbt_2d(spec)
    solver = DeviceSolver2D(mesh, config=config or SolverConfig())
    solver.solve_equilibrium({k: 0.0 for k in mesh.contacts})
    vbe_values = np.asarray(vbe_values, dtype=float)
    ic = np.zeros_like(vbe_values)
    ib = np.zeros_like(vbe_values)
    ok = np.zeros(vbe_values.shape, dtype=bool)
    order = np.argsort(vbe_values)
    for k in order:
        vb = float(vbe_values[k])
        r = solver.solve_bias({"emitter": 0.0, "base": vb, "collector": vb + vcb})
        ic[k] = r.currents["collector"]
        ib[k] = r.currents["base"]
        ok[k] = bool(r.converged)
    area = info["emitter_area_cm"]
    return dict(vbe=vbe_values, ic=ic, ib=ib, jc=ic / area, jb=ib / area,
                beta=np.where(ib != 0, ic / ib, np.nan), converged=ok, solver=solver, mesh=mesh, info=info)


def kroemer_ic_ratio(x_emit: float, x_coll: float, T: float = 300.0, profile: str = "triangular",
                     dos: bool = True, mobility: bool = True, n_quad: int = 400) -> float:
    """Analytic SiGe/Si collector-current ratio at equal V_BE (Kroemer / Moll-Ross).

    Derivation (own words): in a thin base the electron quasi-Fermi level is flat and the
    hole quasi-Fermi level is set by the base contact, so the electron current is
        J_C = q (exp(V_BE/V_T) - 1) / integral_base [ p(y) / (q D_n(y) n_ie^2(y)) ] dy .
    With n_ie^2(y) = n_i,Si^2 * gamma(y) * exp(dEg(y)/kT), gamma = (NcNv)_SiGe/(NcNv)_Si,
    and equal base doping, the ratio to a Si base is
        J_SiGe/J_Si = W_B / integral_0^WB [ exp(-dEg(y)/kT) / (gamma(y) D_n,r(y)) ] dy .
    Box (dEg = dEg0 constant): ratio = gamma * D_n,r * exp(dEg0/kT).
    Linear grade from dEg(0) at the emitter side to dEg(0)+dEg,g at the collector side:
        integral = exp(-dEg(0)/kT) * (kT/dEg,g) * (1 - exp(-dEg,g/kT)) * W_B,
        ratio = gamma * D_n,r * exp(dEg(0)/kT) * (dEg,g/kT) / (1 - exp(-dEg,g/kT)).
    (gamma and D_n,r evaluated as base averages when they vary.)
    """
    from simtcad.constants import K_B, Q_E
    from simtcad.materials_sige import sige_bandgap_reduction, sige_dos_factors, sige_mobility_factors

    kT = K_B * T / Q_E
    t = np.linspace(0.0, 1.0, n_quad)
    if profile == "box":
        x = np.full_like(t, x_coll)
    else:
        x = x_emit + (x_coll - x_emit) * t
    dEg = np.asarray(sige_bandgap_reduction(x), dtype=float)
    w = np.ones_like(t)
    if dos:
        w = w * np.array([np.prod(sige_dos_factors(xx)) for xx in x])
    if mobility:
        w = w * np.array([sige_mobility_factors(xx)[0] for xx in x])
    integrand = np.exp(-dEg / kT) / w
    return float(1.0 / np.trapezoid(integrand, t))
