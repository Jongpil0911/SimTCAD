"""4H-SiC power-device structures and breakdown references.

Structures are quasi-1D (lateral, x) stacks so the existing ionization-integral
path (axis='x') applies unchanged:
  * p+n drift diode (PiN-like, p+ anode / n drift / n+ cathode)
  * Schottky barrier diode (Schottky anode / n drift / n+ cathode)

References:
  - T. Hatakeyama et al., Appl. Phys. Lett. 85, 1380 (2004).
  - T. Kimoto, Jpn. J. Appl. Phys. 58, 018002 (2019) (open access, CC-BY):
    NPT critical fields 2.00, 2.50, 3.34, 5.01 MV/cm at 1e15, 1e16, 1e17, 1e18 cm^-3.
  - B. J. Baliga, Fundamentals of Power Semiconductor Devices (Springer 2008):
    Ec(4H-SiC) = 2.49e6 / (1 - 0.25 log10(N/1e16)) V/cm (as commonly quoted).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from simtcad.constants import EPS_0, Q_E
from simtcad.device.impact import ImpactIonizationModel
from simtcad.device.ionization_integral import ionization_integrals
from simtcad.geom.mesh2d import Contact, Mesh2D, RegionType
from simtcad.materials import sio2_material
from simtcad.materials_sic import SIC_EPS_REL, sic4h_material

SIC_REGION = int(RegionType.SILICON)  # reuse the semiconductor region id; material overridden

KIMOTO_ECRIT_NPT = {1e15: 2.00e6, 1e16: 2.50e6, 1e17: 3.34e6, 1e18: 5.01e6}


def sic_model(name: str = "hatakeyama", T: float = 300.0) -> ImpactIonizationModel:
    return ImpactIonizationModel(name=name, material="SiC", T=T)


def baliga_sic_ecrit(N: float) -> float:
    """Baliga critical field for 4H-SiC [V/cm]."""
    return 2.49e6 / (1.0 - 0.25 * np.log10(N / 1.0e16))


def baliga_sic_bv_npt(N: float, eps_rel: float = SIC_EPS_REL) -> float:
    """NPT BV = eps Ec^2 / (2 q N)."""
    ec = baliga_sic_ecrit(N)
    return eps_rel * EPS_0 * ec * ec / (2.0 * Q_E * N)


def kimoto_bv_npt(N: float, eps_rel: float = SIC_EPS_REL) -> float:
    """NPT BV from Kimoto 2019 critical fields (log-log interpolation in N)."""
    ks = np.array(sorted(KIMOTO_ECRIT_NPT))
    ec = float(np.exp(np.interp(np.log(N), np.log(ks), np.log([KIMOTO_ECRIT_NPT[k] for k in ks]))))
    return eps_rel * EPS_0 * ec * ec / (2.0 * Q_E * N)


def _sic_regions(T: float = 300.0, incomplete: bool = True) -> dict:
    m = sic4h_material(T)
    if not incomplete:
        m = replace(m, E_D=0.0, E_A=0.0)
    return {SIC_REGION: m}


def build_sic_drift_diode(
    Nd: float = 1.0e16,
    W_drift_um: float | None = None,
    kind: str = "pin",
    Na_plus: float = 1.0e19,
    Lp_um: float = 0.5,
    n_plus: float = 1.0e19,
    Ln_plus_um: float = 0.5,
    barrier_eV: float = 1.2,
    height_um: float = 0.2,
    nx: int = 260,
    ny: int = 3,
    T: float = 300.0,
    incomplete: bool = True,
) -> Mesh2D:
    """Quasi-1D 4H-SiC drift diode.

    kind='pin': p+ (Na_plus) anode at x=0; kind='schottky': Schottky anode at x=0.
    W_drift_um=None chooses a non-punch-through drift (long enough for the NPT
    depletion width at breakdown).
    """
    if W_drift_um is None:
        W_drift_um = float(np.clip(3.0e3 * (1.0e16 / Nd) ** 0.85, 4.0, 250.0))
    Lp = (Lp_um if kind == "pin" else 0.0) * 1e-4
    Wd = W_drift_um * 1e-4
    Lnp = Ln_plus_um * 1e-4
    L = Lp + Wd + Lnp
    # graded mesh: fine near the anode junction and near the drift/n+ boundary
    pts = [np.linspace(0.0, L, nx)]
    for xc, span in ((Lp, 0.15 * Wd + 0.05e-4), (Lp + Wd, 0.1 * Wd + 0.05e-4)):
        t = np.linspace(-1.0, 1.0, nx // 2)
        pts.append(np.clip(xc + span * np.sign(t) * t * t, 0.0, L))
    x = np.unique(np.concatenate(pts))
    y = np.linspace(0.0, height_um * 1e-4, ny)
    nxn, nyn = x.size, y.size
    X, _ = np.meshgrid(x, y)
    Nd_arr = np.full_like(X, Nd)
    Na_arr = np.zeros_like(X)
    if kind == "pin":
        left = X < Lp - 1e-12
        Nd_arr[left] = 0.0
        Na_arr[left] = Na_plus
    Nd_arr[X >= Lp + Wd - 1e-12] = n_plus
    net = Nd_arr - Na_arr
    tot = Nd_arr + Na_arr
    cell = np.full((nyn - 1, nxn - 1), SIC_REGION, dtype=np.int32)
    anode = np.array([iy * nxn for iy in range(nyn)], dtype=np.int64)
    cathode = np.array([iy * nxn + nxn - 1 for iy in range(nyn)], dtype=np.int64)
    if kind == "schottky":
        a = Contact("anode", "schottky", anode, barrier_height_eV=barrier_eV, schottky_blocking=False)
    else:
        a = Contact("anode", "ohmic", anode)
    mesh = Mesh2D(
        x=x, y=y, cell_region=cell, net_doping=net, total_doping=tot,
        contacts={"anode": a, "cathode": Contact("cathode", "ohmic", cathode)},
        region_materials=_sic_regions(T, incomplete), Nd=Nd_arr, Na=Na_arr,
    )
    mesh.sic_info = {"Lp": Lp, "Wd": Wd, "L": L, "kind": kind}  # type: ignore[attr-defined]
    return mesh


def depletion_profile(V: float, Nd: float, W_drift: float | None, eps_rel: float = SIC_EPS_REL,
                      vbi: float = 2.8, n_points: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """One-sided n-drift field profile [cm], [V/cm] at reverse bias V (depletion approx.).

    NPT (W_drift None or thicker than the depletion width): triangle.
    PT: trapezoid E(x) = E_max - q Nd x / eps over 0..W_drift.
    """
    eps = eps_rel * EPS_0
    Vt = V + vbi
    w_npt = np.sqrt(2.0 * eps * Vt / (Q_E * Nd))
    if W_drift is None or W_drift >= w_npt:
        x = np.linspace(0.0, w_npt, n_points)
        em = 2.0 * Vt / w_npt
        return x, em * (1.0 - x / w_npt)
    x = np.linspace(0.0, W_drift, n_points)
    em = Vt / W_drift + Q_E * Nd * W_drift / (2.0 * eps)
    return x, em - Q_E * Nd * x / eps


def sic_bv_analytic(
    Nd: float, W_drift_um: float | None = None, model: str = "hatakeyama", T: float = 300.0,
    eps_rel: float = SIC_EPS_REL, vbi: float = 2.8,
) -> dict[str, float]:
    """BV where the ionization integral over the depletion profile reaches 1."""
    mdl = sic_model(model, T)
    W = None if W_drift_um is None else W_drift_um * 1e-4

    def f(V):
        x, E = depletion_profile(V, Nd, W, eps_rel, vbi)
        return ionization_integrals(x, E, mdl)["I"] - 1.0

    bv = float(brentq(f, 1.0, 2.0e5, xtol=1e-3))
    x, E = depletion_profile(bv, Nd, W, eps_rel, vbi)
    w_npt = np.sqrt(2.0 * eps_rel * EPS_0 * (bv + vbi) / (Q_E * Nd))
    return {"bv": bv, "e_peak": float(E[0]), "e_back": float(E[-1]),
            "punch_through": bool(W is not None and W < w_npt), "w_dep_um": float(x[-1] * 1e4)}


def sic_bv_numerical(
    mesh: Mesh2D, v_max: float, model: str = "hatakeyama", dv: float = 5.0,
    T: float = 300.0, config=None, index: int | None = None,
) -> dict:
    """Drift-diffusion reverse sweep (no avalanche feedback) with adaptive bisection;
    BV = reverse voltage where the ionization integral along x reaches 1.

    v_max is the largest reverse-voltage magnitude [V].
    """
    from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
    from simtcad.device.ionization_integral import ionization_integral_solver

    mdl = sic_model(model, T)
    s = DeviceSolver2D(mesh, config=config or SolverConfig())
    s.solve_equilibrium({k: 0.0 for k in mesh.contacts})
    base = {k: 0.0 for k in mesh.contacts}
    Vs, Is, prev_v, prev_I, bv = [0.0], [0.0], 0.0, 0.0, None
    v = 0.0
    while v < v_max - 1e-12:
        target = min(v + dv, v_max)
        r = s._solve_bias_adaptive("anode", -v, -target, base)
        if not r.converged:
            break
        v = target
        ii = ionization_integral_solver(s, mdl, axis="x", index=index)["I"]
        Vs.append(v)
        Is.append(ii)
        if prev_I < 1.0 <= ii:
            f = (1.0 - prev_I) / (ii - prev_I)
            bv = float(prev_v + f * (v - prev_v))
            break
        prev_v, prev_I = v, ii
    return {"bv": bv, "voltage": np.asarray(Vs), "integral": np.asarray(Is),
            "v_last": v, "model": mdl.label, "solver": s}


def build_sic_mosfet_2d(
    Dit_cm2: float = 0.0,
    E_it_eV: float = 0.2,
    L_gate_um: float = 2.0,
    t_ox_nm: float = 50.0,
    Na_body: float = 1.0e17,
    Nd_sd: float = 1.0e19,
    gate_wf_shift: float = 0.0,
    T: float = 300.0,
    incomplete: bool = True,
) -> Mesh2D:
    """Planar 4H-SiC n-MOSFET on a p-body (Al doped), SiO2 gate oxide.

    Dit_cm2: acceptor-like interface trap sheet density at E_c - E_it_eV placed on
    the SiC/SiO2 interface under the gate (single-level representation of Dit).
    """
    from simtcad.geom.mesh2d import SurfaceTrap, build_mosfet_2d, _horizontal_edge_lengths

    mesh = build_mosfet_2d(
        L_gate_um=L_gate_um, L_sd_um=0.5, H_si_um=1.0, t_ox_nm=t_ox_nm, xj_um=0.2,
        Na_sub=Na_body, Nd_sd=Nd_sd, workfunction_shift=gate_wf_shift, doping_profile="box",
    )
    regs = _sic_regions(T, incomplete)
    regs[int(RegionType.OXIDE)] = sio2_material(T)
    mesh.region_materials = regs
    if Dit_cm2 > 0.0:
        nx = mesh.nx
        H = 1.0e-4
        iy = int(np.argmin(np.abs(mesh.y - H)))
        L_sd = 0.5e-4
        L_g = L_gate_um * 1e-4
        ixs = np.where((mesh.x >= L_sd - 1e-12) & (mesh.x <= L_sd + L_g + 1e-12))[0]
        nodes = (iy * nx + ixs).astype(np.int64)
        mesh.surface_traps = [SurfaceTrap(
            name="sic_sio2_acceptor_it", kind="acceptor", conc_cm2=Dit_cm2, energy_eV=E_it_eV,
            node_indices=nodes, edge_lengths_cm=_horizontal_edge_lengths(mesh.x, ixs), ref="Ec",
        )]
    return mesh

# Extended 4H-SiC power-device builders & unipolar trade-off helpers
from simtcad.device.sic_power import (  # noqa: E402, F401
    SIC_CHAN_REGION,
    SIC_DRIFT_REGION,
    build_sic_dmosfet_2d,
    build_sic_jbs_2d,
    build_sic_jte_diode_2d,
    build_sic_umosfet_2d,
    sic_diode_forward_iv,
    sic_drift_ron_sp,
    sic_mosfet_transfer_and_ron,
    sic_sbd_analytic_jv,
    sic_unipolar_npt_point,
    sic_unipolar_optimal_pt,
    sic_poisson_bv_2d,
    sic_vertical_bv_2d,
)
