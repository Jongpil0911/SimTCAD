"""4H-SiC power-device builders, unipolar trade-off, and simulation helpers.

Covers:
  - 1D unipolar Ron,sp-BV trade-off (NPT and optimal PT) vs Kimoto (2019) / Baliga
  - Forward I-V and Ron,sp extraction for SBD / PiN / JBS diodes
  - 2D vertical Junction Barrier Schottky (JBS) diode half-cell
  - 2D Junction Termination Extension (JTE) edge-terminated PiN diode
  - 2D vertical planar 4H-SiC DMOSFET half-cell (with Dit, Qf, JFET region, c-axis drift)
  - 2D vertical trench 4H-SiC UMOSFET half-cell

All parameters and validation benchmarks come strictly from published open-access
literature and analytic theory (see docs/refs/sic.bib).
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from simtcad.constants import EPS_0, K_B, Q_E
from simtcad.device.ionization_integral import edge_electric_field, ionization_integrals
from simtcad.device.sic import (
    SIC_REGION,
    depletion_profile,
    sic_bv_analytic,
    sic_model,
)
from simtcad.geom.mesh2d import (
    Contact,
    Mesh2D,
    RegionType,
    SheetCharge,
    SurfaceTrap,
    _horizontal_edge_lengths,
)
from simtcad.materials import sio2_material
from simtcad.materials_sic import (
    SIC_EPS_PAR,
    SIC_EPS_REL,
    SIC_RICHARDSON_A_STAR,
    caughey_thomas_sic,
    kimoto_mobility_parallel,
    kimoto_sic_limit_ron_sp,
    nitrogen_ionized_fraction,
    schottky_barrier_lowering_ev,
    sic4h_material,
    sic4h_parallel,
)

# Dedicated region IDs for anisotropic 4H-SiC vertical power devices
SIC_DRIFT_REGION = int(RegionType.SILICON)  # vertical c-axis drift (|| <0001>)
SIC_CHAN_REGION = 10                         # lateral / channel region (perp <0001> or custom mu_ch)


# ---------------------------------------------------------------------------
# 1. 1D Unipolar Ron,sp - BV Trade-off (NPT and Optimal PT)
# ---------------------------------------------------------------------------

def sic_drift_ron_sp(
    Nd: float,
    W_drift_um: float,
    T: float = 300.0,
    mobility_model: str = "kimoto",
    incomplete: bool = True,
    two_site: bool = False,
    doping_dependent: bool = True,
) -> float:
    """Specific drift-layer on-resistance Ron,sp = W / (q * n * mu_par) [Ohm*cm^2]."""
    if incomplete:
        n_free, _ = nitrogen_ionized_fraction(
            Nd, T=T, two_site=two_site, doping_dependent=doping_dependent
        )
    else:
        n_free = float(Nd)
    if mobility_model == "kimoto":
        mu = float(kimoto_mobility_parallel(Nd, T=T))
    else:
        mu = float(caughey_thomas_sic(Nd, carrier="n", T=T, direction="par"))
    W_cm = W_drift_um * 1e-4
    return float(W_cm / (Q_E * n_free * mu))


def sic_unipolar_npt_point(
    Nd: float,
    model: str = "niwa",
    T: float = 300.0,
    eps_rel: float = SIC_EPS_PAR,
    mobility_model: str = "kimoto",
    incomplete: bool = True,
) -> dict[str, float]:
    """Compute NPT breakdown voltage, depletion width, peak field, and drift Ron,sp."""
    res = sic_bv_analytic(Nd, W_drift_um=None, model=model, T=T, eps_rel=eps_rel)
    ron = sic_drift_ron_sp(
        Nd, res['w_dep_um'], T=T, mobility_model=mobility_model, incomplete=incomplete
    )
    return {
        'Nd': float(Nd),
        'bv': float(res['bv']),
        'W_drift_um': float(res['w_dep_um']),
        'e_peak': float(res['e_peak']),
        'ron_sp_ohm_cm2': ron,
        'ron_sp_mohm_cm2': ron * 1e3,
    }


def sic_unipolar_optimal_pt(
    bv_target: float,
    model: str = "niwa",
    T: float = 300.0,
    eps_rel: float = SIC_EPS_PAR,
    mobility_model: str = "kimoto",
    incomplete: bool = True,
    vbi: float = 2.8,
) -> dict[str, float]:
    """Find the punch-through (Nd, W_drift) minimizing Ron,sp at a target BV.

    Follows Kimoto (2019) JJAP 58, 018002: for each x = E_edge / E_max in (0.10, 0.55),
    solve for the (Nd, W_drift) pair whose ionization integral equals 1 at bv_target,
    then pick the x that minimizes Ron,sp = W_drift / (q * n * mu_par).
    """
    mdl = sic_model(model, T)
    eps = eps_rel * EPS_0
    Vt = bv_target + vbi

    def solve_for_x(x_ratio: float) -> dict[str, float]:
        def ion_minus_one(Em: float) -> float:
            W = 2.0 * Vt / (Em * (1.0 + x_ratio))
            z = np.linspace(0.0, W, 1200)
            E = Em * (1.0 - (1.0 - x_ratio) * z / W)
            return ionization_integrals(z, E, mdl)['I'] - 1.0

        Em = float(brentq(ion_minus_one, 1.0e6, 9.0e6, xtol=1e2, rtol=1e-5))
        W_cm = 2.0 * Vt / (Em * (1.0 + x_ratio))
        Nd = eps * Em * (1.0 - x_ratio) / (Q_E * W_cm)
        W_um = W_cm * 1e4
        ron = sic_drift_ron_sp(
            Nd, W_um, T=T, mobility_model=mobility_model, incomplete=incomplete
        )
        return {
            'bv': float(bv_target),
            'Nd': float(Nd),
            'W_drift_um': float(W_um),
            'e_peak': float(Em),
            'e_edge': float(Em * x_ratio),
            'x_ratio': float(x_ratio),
            'ron_sp_ohm_cm2': ron,
            'ron_sp_mohm_cm2': ron * 1e3,
            'kimoto_limit_mohm_cm2': float(kimoto_sic_limit_ron_sp(bv_target) * 1e3),
        }

    opt = minimize_scalar(
        lambda xr: solve_for_x(xr)['ron_sp_ohm_cm2'],
        bounds=(0.10, 0.55),
        method="bounded",
        options={'xatol': 1e-3},
    )
    return solve_for_x(float(opt.x))


# ---------------------------------------------------------------------------
# 2. SBD Analytic J-V & Numerical Diode Forward I-V Helper
# ---------------------------------------------------------------------------

def sic_sbd_analytic_jv(
    V: np.ndarray,
    barrier_eV: float,
    Nd: float,
    W_drift_um: float,
    T: float = 300.0,
    n_ideality: float = 1.0,
    r_sub_ohm_cm2: float = 0.0,
    A_star: float = SIC_RICHARDSON_A_STAR,
) -> dict[str, np.ndarray | float]:
    """Analytic thermionic-emission + series drift-resistance J-V for a 4H-SiC SBD.

    Solves V = n*Vt*ln(J/Js + 1) + J * Ron_sp for J [A/cm^2] at each forward bias V.
    """
    V = np.asarray(V, dtype=np.float64)
    vt = K_B * T / Q_E
    Js = A_star * (T ** 2) * math.exp(-barrier_eV / vt)
    r_drift = sic_drift_ron_sp(Nd, W_drift_um, T=T, mobility_model='kimoto', incomplete=True)
    r_tot = r_drift + r_sub_ohm_cm2
    J = np.zeros_like(V)
    for i, v in enumerate(V):
        if v <= 0.0:
            J[i] = 0.0
            continue
        j_hi = max(v / max(r_tot, 1e-9), Js * math.exp(min(v / (n_ideality * vt), 80.0)), 1e-12)
        j_hi = min(j_hi, 1e6)
        def f(j: float) -> float:
            return n_ideality * vt * math.log1p(j / Js) + j * r_tot - float(v)
        if f(j_hi) < 0.0:
            j_hi = 1e7
        J[i] = float(brentq(f, 0.0, j_hi, xtol=1e-15, rtol=1e-10))
    return {'V': V, 'J_A_cm2': J, 'Js_A_cm2': Js, 'r_drift_ohm_cm2': r_drift, 'r_tot_ohm_cm2': r_tot}


def sic_diode_forward_iv(
    mesh: Mesh2D,
    v_max: float = 2.5,
    dv: float = 0.1,
    anode_contacts: tuple[str, ...] = ('anode',),
    area_cm: float | None = None,
    config=None,
) -> dict:
    """Forward I-V sweep for a quasi-1D or 2D SiC diode; returns J [A/cm^2] and Ron,sp."""
    from simtcad.device.solver2d import DeviceSolver2D, SolverConfig

    cfg = config or SolverConfig(mobility_model='caughey_thomas', enable_srh=True, ptc_fallback=False, conservation_floor=1e-9)
    s = DeviceSolver2D(mesh, config=cfg)
    base = {k: 0.0 for k in mesh.contacts}
    s.solve_equilibrium(base)
    if area_cm is None:
        info = getattr(mesh, 'sic_info', {})
        if 'W_half' in info:
            area_cm = float(info['W_half'])
        else:
            area_cm = float(mesh.y[-1] - mesh.y[0])
    Vs, Js = [0.0], [0.0]
    v = 0.0
    converged_all = True
    while v < v_max - 1e-12:
        target = min(v + dv, v_max)
        biases = dict(base)
        for ac in anode_contacts:
            biases[ac] = target
        r = s.solve_bias(biases)
        if not r.converged:
            mid = 0.5 * (v + target)
            b_mid = dict(base)
            for ac in anode_contacts:
                b_mid[ac] = mid
            rm = s.solve_bias(b_mid)
            if not rm.converged:
                converged_all = False
                break
            r = s.solve_bias(biases)
            if not r.converged:
                converged_all = False
                break
        v = target
        I_tot = sum(float(r.currents.get(ac, 0.0)) for ac in anode_contacts)
        Vs.append(v)
        Js.append(abs(I_tot) / area_cm)
    V_arr = np.asarray(Vs)
    J_arr = np.asarray(Js)
    ron_sp = float('nan')
    hi = np.where(J_arr > 10.0)[0]
    if hi.size >= 2:
        i1, i2 = int(hi[-2]), int(hi[-1])
        if J_arr[i2] > J_arr[i1]:
            ron_sp = float((V_arr[i2] - V_arr[i1]) / (J_arr[i2] - J_arr[i1]))
    v_on = float('nan')
    if np.any(J_arr >= 1.0):
        idx = int(np.argmax(J_arr >= 1.0))
        if idx > 0 and J_arr[idx] > J_arr[idx - 1]:
            f = (1.0 - J_arr[idx - 1]) / (J_arr[idx] - J_arr[idx - 1])
            v_on = float(V_arr[idx - 1] + f * (V_arr[idx] - V_arr[idx - 1]))
    return {
        'voltage': V_arr,
        'J_A_cm2': J_arr,
        'ron_sp_ohm_cm2': ron_sp,
        'ron_sp_mohm_cm2': ron_sp * 1e3 if np.isfinite(ron_sp) else float('nan'),
        'v_on_1A_cm2': v_on,
        'converged': converged_all,
        'solver': s,
    }


# ---------------------------------------------------------------------------
# 3. 2D Vertical JBS (Junction Barrier Schottky) Diode
# ---------------------------------------------------------------------------

def _sic_vertical_regions(
    T: float = 300.0,
    incomplete: bool = True,
    channel_mu_scale: float = 1.0,
    include_oxide: bool = False,
) -> dict:
    m_par = sic4h_parallel(T)
    m_ch = sic4h_material(T)
    if channel_mu_scale != 1.0:
        m_ch = replace(
            m_ch,
            mu_n_min=m_ch.mu_n_min * channel_mu_scale,
            mu_n_max=m_ch.mu_n_max * channel_mu_scale,
            mu_n0=m_ch.mu_n0 * channel_mu_scale,
        )
    if not incomplete:
        m_par = replace(m_par, E_D=0.0, E_A=0.0)
        m_ch = replace(m_ch, E_D=0.0, E_A=0.0)
    regs = {SIC_DRIFT_REGION: m_par, SIC_CHAN_REGION: m_ch}
    if include_oxide:
        regs[int(RegionType.OXIDE)] = sio2_material(T)
    return regs


def _graded_segment(a: float, b: float, n: int, bias: str = 'both') -> np.ndarray:
    """1D grid from a to b with optional refinement at ends."""
    if n <= 2:
        return np.linspace(a, b, max(n, 2))
    t = np.linspace(0.0, 1.0, n)
    if bias == 'left':
        s = t ** 1.6
    elif bias == 'right':
        s = 1.0 - (1.0 - t) ** 1.6
    elif bias == 'both':
        s = 0.5 * (1.0 - np.cos(np.pi * t))
    else:
        s = t
    return a + (b - a) * s


def build_sic_jbs_2d(
    Nd: float = 8.0e15,
    W_drift_um: float = 10.0,
    Wp_half_um: float = 1.0,
    Ws_half_um: float = 1.5,
    dp_um: float = 0.8,
    Na_pplus: float = 1.0e19,
    W_sub_um: float = 1.0,
    Nd_sub: float = 1.0e19,
    barrier_eV: float = 1.20,
    T: float = 300.0,
    incomplete: bool = True,
    nx_p: int = 10,
    nx_s: int = 14,
    ny_p: int = 12,
    ny_drift: int = 28,
    ny_sub: int = 6,
) -> Mesh2D:
    """2D vertical 4H-SiC Junction Barrier Schottky (JBS) diode half-cell.

    Coordinates: x in [0, Wp_half + Ws_half] (left: p+ grid, right: Schottky window),
    y in [0, W_sub + W_drift] (y=0: n+ cathode, y=H: anode).
    Two anode contacts share the anode bias: 'anode_p' (ohmic on p+) and 'anode_s' (Schottky).
    Set Wp_half_um=0 to obtain a plain 2D Schottky barrier diode.
    """
    Wp = Wp_half_um * 1e-4
    Ws = Ws_half_um * 1e-4
    W_half = Wp + Ws
    dp = dp_um * 1e-4
    Wd = W_drift_um * 1e-4
    Wsub = W_sub_um * 1e-4
    H = Wsub + Wd

    if Wp > 0.0:
        x = np.unique(np.concatenate([
            _graded_segment(0.0, Wp, nx_p, 'right'),
            _graded_segment(Wp, W_half, nx_s, 'left'),
        ]))
    else:
        x = np.linspace(0.0, W_half, max(nx_s, 6))
    y = np.unique(np.concatenate([
        _graded_segment(0.0, Wsub, ny_sub, 'right'),
        _graded_segment(Wsub, H - dp, ny_drift, 'both'),
        _graded_segment(H - dp, H, ny_p, 'both'),
    ]))
    nx, ny = x.size, y.size
    X, Y = np.meshgrid(x, y)
    Nd_arr = np.full_like(X, Nd)
    Na_arr = np.zeros_like(X)
    Nd_arr[Y <= Wsub + 1e-12] = Nd_sub
    if Wp > 0.0:
        p_mask = (X <= Wp + 1e-12) & (Y >= H - dp - 1e-12)
        Nd_arr[p_mask] = 0.0
        Na_arr[p_mask] = Na_pplus
    net = Nd_arr - Na_arr
    tot = Nd_arr + Na_arr
    cell = np.full((ny - 1, nx - 1), SIC_DRIFT_REGION, dtype=np.int32)

    cathode_nodes = np.arange(nx, dtype=np.int64)
    top_row = (ny - 1) * nx
    contacts: dict[str, Contact] = {
        'cathode': Contact('cathode', 'ohmic', cathode_nodes),
    }
    if Wp > 0.0:
        ix_p = np.where(x <= Wp + 1e-12)[0]
        ix_s = np.where(x > Wp + 1e-12)[0]
        contacts['anode_p'] = Contact('anode_p', 'ohmic', (top_row + ix_p).astype(np.int64))
        contacts['anode_s'] = Contact(
            'anode_s', 'schottky', (top_row + ix_s).astype(np.int64),
            barrier_height_eV=barrier_eV, schottky_blocking=False,
        )
    else:
        ix_s = np.arange(nx, dtype=np.int64)
        contacts['anode_s'] = Contact(
            'anode_s', 'schottky', (top_row + ix_s).astype(np.int64),
            barrier_height_eV=barrier_eV, schottky_blocking=False,
        )

    mesh = Mesh2D(
        x=x, y=y, cell_region=cell, net_doping=net, total_doping=tot,
        contacts=contacts, region_materials=_sic_vertical_regions(T, incomplete),
        Nd=Nd_arr, Na=Na_arr,
    )
    mesh.sic_info = {  # type: ignore[attr-defined]
        'kind': 'jbs' if Wp > 0 else 'sbd_2d', 'W_half': W_half, 'Wp': Wp, 'Ws': Ws,
        'dp': dp, 'Wd': Wd, 'Wsub': Wsub, 'H': H, 'Nd': Nd, 'barrier_eV': barrier_eV,
    }
    return mesh


def sic_vertical_bv_2d(
    mesh: Mesh2D,
    v_max: float,
    sweep_contacts: tuple[str, ...],
    sweep_sign: float = -1.0,
    model: str = "niwa",
    dv: float = 25.0,
    T: float = 300.0,
    fixed_biases: dict[str, float] | None = None,
    config=None,
) -> dict:
    """2D reverse-blocking sweep with worst-case vertical ionization integral.

    Evaluates I(x_i) along every vertical semiconductor cutline x_i at each bias step
    and interpolates BV where max_i I(x_i) = 1. Also records peak semiconductor E.
    """
    from simtcad.device.solver2d import DeviceSolver2D, SolverConfig

    mdl = sic_model(model, T)
    cfg = config or SolverConfig(mobility_model='caughey_thomas', enable_srh=True, ptc_fallback=False, conservation_floor=1e-9)
    s = DeviceSolver2D(mesh, config=cfg)
    base = {k: 0.0 for k in mesh.contacts}
    if fixed_biases:
        base.update(fixed_biases)
    s.solve_equilibrium({k: 0.0 for k in mesh.contacts})

    semi_2d = s.is_semi.reshape(mesh.ny, mesh.nx)

    def max_vertical_ion() -> tuple[float, float, int]:
        _, y, Ex, Ey = edge_electric_field(s)
        Emag = np.hypot(Ex, Ey)
        best_I, best_E, best_ix = 0.0, 0.0, 0
        for ix in range(mesh.nx):
            mask = semi_2d[:, ix]
            if np.count_nonzero(mask) < 4:
                continue
            ys = y[mask]
            Es = Emag[mask, ix]
            ep = float(np.max(Es))
            if ep > best_E:
                best_E = ep
            ii = ionization_integrals(ys, Es, mdl)['I']
            if ii > best_I:
                best_I = ii
                best_ix = ix
        return best_I, best_E, best_ix

    Vs, Is, Es_pk = [0.0], [0.0], [0.0]
    prev_v, prev_I, bv = 0.0, 0.0, None
    v = 0.0
    step = dv
    while v < v_max - 1e-12:
        target = min(v + step, v_max)
        biases = dict(base)
        for c in sweep_contacts:
            biases[c] = sweep_sign * target
        r = s.solve_bias(biases)
        if not r.converged:
            step *= 0.5
            if step < 0.5:
                break
            continue
        v = target
        step = min(dv, step * 1.5)
        ii, ep, _ = max_vertical_ion()
        Vs.append(v)
        Is.append(ii)
        Es_pk.append(ep)
        if prev_I < 1.0 <= ii:
            f = (1.0 - prev_I) / (ii - prev_I)
            bv = float(prev_v + f * (v - prev_v))
            break
        prev_v, prev_I = v, ii
    return {
        'bv': bv, 'voltage': np.asarray(Vs), 'integral': np.asarray(Is),
        'e_peak': np.asarray(Es_pk), 'v_last': v, 'model': mdl.label, 'solver': s,
    }


# ---------------------------------------------------------------------------
# 4. 2D JTE (Junction Termination Extension) Edge-Terminated PiN Diode
# ---------------------------------------------------------------------------

def build_sic_jte_diode_2d(
    Nd: float = 1.0e16,
    W_drift_um: float = 12.0,
    W_anode_um: float = 4.0,
    L_jte_um: float = 12.0,
    W_edge_um: float = 6.0,
    d_anode_um: float = 0.8,
    d_jte_um: float = 0.6,
    Q_jte_cm2: float = 1.4e13,
    Na_anode: float = 1.0e19,
    W_sub_um: float = 1.0,
    Nd_sub: float = 1.0e19,
    T: float = 300.0,
    incomplete: bool = True,
) -> Mesh2D:
    """2D 4H-SiC PiN diode with single-zone Junction Termination Extension (JTE).

    Set Q_jte_cm2=0.0 for an unterminated planar junction (strong corner crowding).
    Optimal single-zone JTE dose in 4H-SiC is ~eps_s * Ec / q ~ 1.3-1.6e13 cm^-2.
    """
    Wa = W_anode_um * 1e-4
    Lj = L_jte_um * 1e-4
    We = W_edge_um * 1e-4
    Wtot = Wa + Lj + We
    da = d_anode_um * 1e-4
    dj = d_jte_um * 1e-4
    Wd = W_drift_um * 1e-4
    Wsub = W_sub_um * 1e-4
    H = Wsub + Wd

    x = np.unique(np.concatenate([
        _graded_segment(0.0, Wa, 10, 'right'),
        _graded_segment(Wa, Wa + Lj, 18, 'both'),
        _graded_segment(Wa + Lj, Wtot, 10, 'left'),
    ]))
    y = np.unique(np.concatenate([
        _graded_segment(0.0, Wsub, 5, 'right'),
        _graded_segment(Wsub, H - da, 22, 'both'),
        _graded_segment(H - da, H, 10, 'both'),
    ]))
    nx, ny = x.size, y.size
    X, Y = np.meshgrid(x, y)
    Nd_arr = np.full_like(X, Nd)
    Na_arr = np.zeros_like(X)
    Nd_arr[Y <= Wsub + 1e-12] = Nd_sub

    anode_mask = (X <= Wa + 1e-12) & (Y >= H - da - 1e-12)
    Nd_arr[anode_mask] = 0.0
    Na_arr[anode_mask] = Na_anode

    if Q_jte_cm2 > 0.0 and Lj > 0.0:
        Na_jte = Q_jte_cm2 / dj
        jte_mask = (X > Wa + 1e-12) & (X <= Wa + Lj + 1e-12) & (Y >= H - dj - 1e-12)
        Nd_arr[jte_mask] = 0.0
        Na_arr[jte_mask] = Na_jte

    net = Nd_arr - Na_arr
    tot = Nd_arr + Na_arr
    cell = np.full((ny - 1, nx - 1), SIC_DRIFT_REGION, dtype=np.int32)
    cathode_nodes = np.arange(nx, dtype=np.int64)
    ix_a = np.where(x <= Wa + 1e-12)[0]
    anode_nodes = ((ny - 1) * nx + ix_a).astype(np.int64)
    mesh = Mesh2D(
        x=x, y=y, cell_region=cell, net_doping=net, total_doping=tot,
        contacts={
            'anode': Contact('anode', 'ohmic', anode_nodes),
            'cathode': Contact('cathode', 'ohmic', cathode_nodes),
        },
        region_materials=_sic_vertical_regions(T, incomplete),
        Nd=Nd_arr, Na=Na_arr,
    )
    mesh.sic_info = {  # type: ignore[attr-defined]
        'kind': 'jte_pin', 'W_half': Wtot, 'Wa': Wa, 'Lj': Lj, 'Q_jte_cm2': Q_jte_cm2, 'H': H,
    }
    return mesh


# ---------------------------------------------------------------------------
# 5. 2D Vertical Planar 4H-SiC DMOSFET Half-Cell
# ---------------------------------------------------------------------------

def build_sic_dmosfet_2d(
    Nd_drift: float = 2.0e16,
    W_drift_um: float = 6.0,
    W_jfet_half_um: float = 0.6,
    N_jfet: float = 4.0e16,
    L_ch_um: float = 0.5,
    W_nplus_um: float = 1.1,
    W_pplus_um: float = 1.0,
    d_pwell_um: float = 0.8,
    d_nplus_um: float = 0.25,
    Na_pwell: float = 2.0e17,
    Na_pplus: float = 1.0e19,
    Nd_nplus: float = 1.0e19,
    W_sub_um: float = 0.8,
    Nd_sub: float = 1.0e19,
    t_ox_nm: float = 40.0,
    Dit_cm2: float = 1.0e12,
    E_it_eV: float = 0.2,
    Qf_cm2: float = 0.0,
    gate_wf_shift: float = -0.5,
    channel_mu_scale: float = 1.0,
    T: float = 300.0,
    incomplete: bool = True,
) -> Mesh2D:
    """2D vertical planar 4H-SiC DMOSFET half-cell.

    Default geometry mirrors a 650 V planar 4H-SiC DMOSFET (Zhu et al., Materials 15, 5995, 2022):
      x in [0, W_pplus + W_nplus + L_ch + W_jfet_half]:
        [0, W_pplus]: p+ body contact (source ohmic)
        [W_pplus, W_pplus + W_nplus]: n+ source (source ohmic)
        [W_pplus + W_nplus, W_pplus + W_nplus + L_ch]: MOS channel under gate oxide
        [W_pplus + W_nplus + L_ch, W_half]: JFET region under gate oxide
      y in [0, W_sub + W_drift + t_ox]:
        y=0: n+ drain ohmic contact
        y=W_sub+W_drift: SiC/SiO2 interface (with Dit and Qf)
        y=W_sub+W_drift+t_ox: gate contact over oxide
    Drift cells use c-axis 4H-SiC mobility; top channel/p-well cells use basal-plane
    4H-SiC mobility optionally scaled by channel_mu_scale (declared when < 1.0).
    """
    Wpp = W_pplus_um * 1e-4
    Wnp = W_nplus_um * 1e-4
    Lch = L_ch_um * 1e-4
    Wjf = W_jfet_half_um * 1e-4
    x_src_end = Wpp + Wnp
    x_ox_start = Wpp + 0.7 * Wnp
    x_ch_end = x_src_end + Lch
    W_half = x_ch_end + Wjf

    Wsub = W_sub_um * 1e-4
    Wd = W_drift_um * 1e-4
    H_semi = Wsub + Wd
    dpw = d_pwell_um * 1e-4
    dnp = d_nplus_um * 1e-4
    tox = t_ox_nm * 1e-7
    H_tot = H_semi + tox

    x = np.unique(np.concatenate([
        _graded_segment(0.0, Wpp, 6, 'right'),
        _graded_segment(Wpp, x_ox_start, 5, 'both'),
        _graded_segment(x_ox_start, x_src_end, 5, 'right'),
        _graded_segment(x_src_end, x_ch_end, 14, 'both'),
        _graded_segment(x_ch_end, W_half, 10, 'left'),
    ]))
    y_semi = np.unique(np.concatenate([
        _graded_segment(0.0, Wsub, 4, 'right'),
        _graded_segment(Wsub, H_semi - dpw, 14, 'both'),
        _graded_segment(H_semi - dpw, H_semi - dnp, 8, 'both'),
        _graded_segment(H_semi - dnp, H_semi, 10, 'right'),
    ]))
    y_ox = np.linspace(H_semi, H_tot, 4)[1:]
    y = np.concatenate([y_semi, y_ox])

    nx, ny = x.size, y.size
    X, Y = np.meshgrid(x, y)
    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    XC, YC = np.meshgrid(xc, yc)

    cell = np.full((ny - 1, nx - 1), SIC_DRIFT_REGION, dtype=np.int32)
    ox_cells = YC > H_semi
    cell[ox_cells] = int(RegionType.OXIDE)
    ch_cells = (YC <= H_semi) & (YC >= H_semi - dnp) & (XC >= x_src_end) & (XC <= x_ch_end)
    cell[ch_cells] = SIC_CHAN_REGION

    Nd_arr = np.full_like(X, Nd_drift)
    Na_arr = np.zeros_like(X)
    Nd_arr[Y <= Wsub + 1e-12] = Nd_sub
    jfet_mask = (Y >= H_semi - dpw - 1e-12) & (Y <= H_semi + 1e-12) & (X > x_ch_end + 1e-12)
    Nd_arr[jfet_mask] = N_jfet
    pw_mask = (Y >= H_semi - dpw - 1e-12) & (Y <= H_semi + 1e-12) & (X <= x_ch_end + 1e-12)
    Nd_arr[pw_mask] = 0.0
    Na_arr[pw_mask] = Na_pwell
    pp_mask = (Y >= H_semi - dnp - 1e-12) & (Y <= H_semi + 1e-12) & (X <= Wpp + 1e-12)
    Nd_arr[pp_mask] = 0.0
    Na_arr[pp_mask] = Na_pplus
    np_mask = (Y >= H_semi - dnp - 1e-12) & (Y <= H_semi + 1e-12) & (X > Wpp + 1e-12) & (X <= x_src_end + 1e-12)
    Nd_arr[np_mask] = Nd_nplus
    Na_arr[np_mask] = 0.0
    ox_nodes = Y > H_semi + 1e-12
    Nd_arr[ox_nodes] = 0.0
    Na_arr[ox_nodes] = 0.0

    net = Nd_arr - Na_arr
    tot = Nd_arr + Na_arr

    iy_semi_top = int(np.argmin(np.abs(y - H_semi)))
    drain_nodes = np.arange(nx, dtype=np.int64)
    ix_src = np.where(x <= x_ox_start - 1e-12)[0]
    source_nodes = (iy_semi_top * nx + ix_src).astype(np.int64)
    ix_gate = np.where(x >= x_ox_start - 1e-12)[0]
    gate_nodes = ((ny - 1) * nx + ix_gate).astype(np.int64)

    surface_traps: list[SurfaceTrap] = []
    sheet_charges: list[SheetCharge] = []
    ix_if = np.where(x >= x_ox_start - 1e-12)[0]
    if_nodes = (iy_semi_top * nx + ix_if).astype(np.int64)
    if_edges = _horizontal_edge_lengths(x, ix_if)
    if Dit_cm2 > 0.0:
        surface_traps.append(SurfaceTrap(
            name='sic_sio2_acceptor_it', kind='acceptor', conc_cm2=Dit_cm2,
            energy_eV=E_it_eV, node_indices=if_nodes, edge_lengths_cm=if_edges, ref='Ec',
        ))
    if abs(Qf_cm2) > 0.0:
        sheet_charges.append(SheetCharge(
            name='sic_sio2_fixed_qf', sigma_cm2=Qf_cm2,
            node_indices=if_nodes, edge_lengths_cm=if_edges,
        ))

    mesh = Mesh2D(
        x=x, y=y, cell_region=cell, net_doping=net, total_doping=tot,
        contacts={
            'drain': Contact('drain', 'ohmic', drain_nodes),
            'source': Contact('source', 'ohmic', source_nodes),
            'gate': Contact('gate', 'gate', gate_nodes, workfunction_shift=gate_wf_shift),
        },
        region_materials=_sic_vertical_regions(T, incomplete, channel_mu_scale=channel_mu_scale, include_oxide=True),
        surface_traps=surface_traps, sheet_charges=sheet_charges,
        Nd=Nd_arr, Na=Na_arr,
    )
    mesh.sic_info = {  # type: ignore[attr-defined]
        'kind': 'dmosfet', 'W_half': W_half, 'W_pitch': 2.0 * W_half,
        'L_ch': Lch, 'W_jfet_half': Wjf, 'Wd': Wd, 'H_semi': H_semi, 'tox': tox,
        'Nd_drift': Nd_drift, 'N_jfet': N_jfet, 'Dit_cm2': Dit_cm2, 'Qf_cm2': Qf_cm2,
        'channel_mu_scale': channel_mu_scale,
    }
    return mesh


# ---------------------------------------------------------------------------
# 6. 2D Vertical Trench 4H-SiC UMOSFET Half-Cell
# ---------------------------------------------------------------------------

def build_sic_umosfet_2d(
    Nd_drift: float = 2.0e16,
    W_drift_um: float = 6.0,
    W_mesa_half_um: float = 1.5,
    W_trench_half_um: float = 0.5,
    d_trench_um: float = 1.2,
    d_pbody_um: float = 0.9,
    d_nplus_um: float = 0.25,
    Na_pbody: float = 2.0e17,
    Nd_nplus: float = 1.0e19,
    W_sub_um: float = 0.8,
    Nd_sub: float = 1.0e19,
    t_ox_nm: float = 50.0,
    Dit_cm2: float = 1.0e12,
    E_it_eV: float = 0.2,
    Qf_cm2: float = 0.0,
    gate_wf_shift: float = -0.5,
    channel_mu_scale: float = 1.0,
    T: float = 300.0,
    incomplete: bool = True,
) -> Mesh2D:
    """2D vertical trench 4H-SiC UMOSFET half-cell on an orthogonal grid.

    Left [0, W_mesa_half]: n+ source over p-body (vertical channel along trench sidewall).
    Right [W_mesa_half, W_mesa_half + W_trench_half]: gate oxide trench down to d_trench,
    with gate contact on the inner trench walls/top. Eliminates JFET resistance.
    """
    Wm = W_mesa_half_um * 1e-4
    Wt = W_trench_half_um * 1e-4
    W_half = Wm + Wt
    Wsub = W_sub_um * 1e-4
    Wd = W_drift_um * 1e-4
    H = Wsub + Wd
    dt = d_trench_um * 1e-4
    dpb = d_pbody_um * 1e-4
    dnp = d_nplus_um * 1e-4
    tox = t_ox_nm * 1e-7

    x_src_split = 0.4 * Wm
    x_ox_in = Wm + tox
    y_tr_bot = H - dt
    y_ox_in = y_tr_bot + tox

    x = np.unique(np.concatenate([
        _graded_segment(0.0, x_src_split, 5, 'right'),
        _graded_segment(x_src_split, Wm, 10, 'right'),
        np.linspace(Wm, x_ox_in, 4),
        _graded_segment(x_ox_in, W_half, 5, 'left'),
    ]))
    y = np.unique(np.concatenate([
        _graded_segment(0.0, Wsub, 4, 'right'),
        _graded_segment(Wsub, y_tr_bot, 14, 'both'),
        np.linspace(y_tr_bot, y_ox_in, 4),
        _graded_segment(y_ox_in, H - dpb, 6, 'both'),
        _graded_segment(H - dpb, H - dnp, 12, 'both'),
        _graded_segment(H - dnp, H, 6, 'both'),
    ]))
    nx, ny = x.size, y.size
    X, Y = np.meshgrid(x, y)
    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    XC, YC = np.meshgrid(xc, yc)

    cell = np.full((ny - 1, nx - 1), SIC_DRIFT_REGION, dtype=np.int32)
    trench_cells = (XC > Wm) & (YC > y_tr_bot)
    cell[trench_cells] = int(RegionType.OXIDE)
    ch_cells = (XC <= Wm) & (XC >= Wm - 0.15e-4) & (YC >= H - dpb) & (YC <= H - dnp)
    cell[ch_cells] = SIC_CHAN_REGION

    Nd_arr = np.full_like(X, Nd_drift)
    Na_arr = np.zeros_like(X)
    Nd_arr[Y <= Wsub + 1e-12] = Nd_sub
    pb_mask = (X <= Wm + 1e-12) & (Y >= H - dpb - 1e-12)
    Nd_arr[pb_mask] = 0.0
    Na_arr[pb_mask] = Na_pbody
    pp_mask = (X <= x_src_split + 1e-12) & (Y >= H - dnp - 1e-12)
    Nd_arr[pp_mask] = 0.0
    Na_arr[pp_mask] = 1.0e19
    np_mask = (X > x_src_split + 1e-12) & (X <= Wm + 1e-12) & (Y >= H - dnp - 1e-12)
    Nd_arr[np_mask] = Nd_nplus
    Na_arr[np_mask] = 0.0
    ox_nodes = (X > Wm + 1e-12) & (Y > y_tr_bot + 1e-12)
    Nd_arr[ox_nodes] = 0.0
    Na_arr[ox_nodes] = 0.0

    net = Nd_arr - Na_arr
    tot = Nd_arr + Na_arr

    drain_nodes = np.arange(nx, dtype=np.int64)
    ix_src = np.where(x <= Wm - 0.05e-4)[0]
    source_nodes = ((ny - 1) * nx + ix_src).astype(np.int64)
    gate_mask = (X >= x_ox_in - 1e-12) & (Y >= y_ox_in - 1e-12)
    gate_nodes = np.flatnonzero(gate_mask).astype(np.int64)

    ix_sw = int(np.argmin(np.abs(x - Wm)))
    iys = np.where(y >= y_tr_bot - 1e-12)[0]
    sw_nodes = (iys * nx + ix_sw).astype(np.int64)
    sw_edges = _horizontal_edge_lengths(y, iys)
    surface_traps: list[SurfaceTrap] = []
    sheet_charges: list[SheetCharge] = []
    if Dit_cm2 > 0.0:
        surface_traps.append(SurfaceTrap(
            name='sic_trench_acceptor_it', kind='acceptor', conc_cm2=Dit_cm2,
            energy_eV=E_it_eV, node_indices=sw_nodes, edge_lengths_cm=sw_edges, ref='Ec',
        ))
    if abs(Qf_cm2) > 0.0:
        sheet_charges.append(SheetCharge(
            name='sic_trench_fixed_qf', sigma_cm2=Qf_cm2,
            node_indices=sw_nodes, edge_lengths_cm=sw_edges,
        ))

    mesh = Mesh2D(
        x=x, y=y, cell_region=cell, net_doping=net, total_doping=tot,
        contacts={
            'drain': Contact('drain', 'ohmic', drain_nodes),
            'source': Contact('source', 'ohmic', source_nodes),
            'gate': Contact('gate', 'gate', gate_nodes, workfunction_shift=gate_wf_shift),
        },
        region_materials=_sic_vertical_regions(T, incomplete, channel_mu_scale=channel_mu_scale, include_oxide=True),
        surface_traps=surface_traps, sheet_charges=sheet_charges,
        Nd=Nd_arr, Na=Na_arr,
    )
    mesh.sic_info = {  # type: ignore[attr-defined]
        'kind': 'umosfet', 'W_half': W_half, 'W_pitch': 2.0 * W_half,
        'd_trench': dt, 'd_pbody': dpb, 'Wd': Wd, 'H_semi': H, 'tox': tox,
        'Nd_drift': Nd_drift, 'Dit_cm2': Dit_cm2, 'Qf_cm2': Qf_cm2,
    }
    return mesh


# ---------------------------------------------------------------------------
# 7. MOSFET Transfer / Ron,sp / Off-state BV Extraction
# ---------------------------------------------------------------------------

def sic_mosfet_transfer_and_ron(
    mesh: Mesh2D,
    vgs_max: float = 20.0,
    vds_lin: float = 0.1,
    n_pts: int = 41,
    j_th_A_cm2: float = 0.1,
    config=None,
) -> dict:
    """Transfer sweep Id(Vg) at linear Vd; extract Vth (const-J and gm-extrap) and Ron,sp."""
    from simtcad.device.solver2d import DeviceSolver2D, SolverConfig

    cfg = config or SolverConfig(mobility_model='caughey_thomas', enable_srh=True, ptc_fallback=False, conservation_floor=1e-9)
    s = DeviceSolver2D(mesh, config=cfg)
    s.solve_equilibrium({'drain': 0.0, 'source': 0.0, 'gate': 0.0})
    s.solve_bias({'drain': vds_lin, 'source': 0.0, 'gate': 0.0})

    W_half = float(getattr(mesh, 'sic_info', {}).get('W_half', mesh.x[-1] - mesh.x[0]))
    vg_grid = np.linspace(0.0, vgs_max, n_pts)
    Vs, Ids, Jds = [], [], []
    prev_vg = 0.0
    converged_all = True
    for vg in vg_grid:
        r = s._solve_bias_adaptive('gate', prev_vg, float(vg), {'drain': vds_lin, 'source': 0.0})
        if not r.converged:
            converged_all = False
            break
        prev_vg = float(vg)
        id_val = abs(float(r.currents.get('drain', 0.0)))
        Vs.append(prev_vg)
        Ids.append(id_val)
        Jds.append(id_val / W_half)

    V_arr = np.asarray(Vs)
    Id_arr = np.asarray(Ids)
    Jd_arr = np.asarray(Jds)
    vth_gm = float('nan')
    gm_max = 0.0
    if V_arr.size >= 4:
        gm = np.gradient(Jd_arr, V_arr)
        idx = int(np.argmax(gm))
        gm_max = float(gm[idx])
        if gm_max > 0.0:
            vth_gm = float(V_arr[idx] - Jd_arr[idx] / gm_max - 0.5 * vds_lin)
    vth_cc = float('nan')
    if np.any(Jd_arr >= j_th_A_cm2):
        idx = int(np.argmax(Jd_arr >= j_th_A_cm2))
        if idx > 0 and Jd_arr[idx] > Jd_arr[idx - 1]:
            f = (j_th_A_cm2 - Jd_arr[idx - 1]) / (Jd_arr[idx] - Jd_arr[idx - 1])
            vth_cc = float(V_arr[idx - 1] + f * (V_arr[idx] - V_arr[idx - 1]))
    ron_sp = float(vds_lin / Jd_arr[-1]) if (Jd_arr.size > 0 and Jd_arr[-1] > 0.0) else float('nan')
    return {
        'vg': V_arr, 'Id_A_cm': Id_arr, 'Jd_A_cm2': Jd_arr,
        'vth_gm': vth_gm, 'vth_cc': vth_cc, 'gm_max_S_cm2': gm_max,
        'ron_sp_ohm_cm2': ron_sp, 'ron_sp_mohm_cm2': ron_sp * 1e3 if np.isfinite(ron_sp) else float('nan'),
        'W_half_cm': W_half, 'converged': converged_all, 'solver': s,
    }

# ---------------------------------------------------------------------------
# 8. Fast 2D Reverse-Blocking Nonlinear Poisson + Ionization-Integral BV
# ---------------------------------------------------------------------------

def sic_poisson_bv_2d(
    mesh: Mesh2D,
    v_max: float,
    high_contacts: tuple[str, ...] = ('cathode',),
    model: str = "niwa",
    dv: float = 50.0,
    T: float = 300.0,
    fixed_biases: dict[str, float] | None = None,
    allow_horizontal_trace: bool = False,
) -> dict:
    """2D reverse-blocking electrostatic Poisson solver + ionization-integral BV.

    Below avalanche onset in wide-bandgap 4H-SiC (ni ~ 8.5e-9 cm^-3), reverse leakage
    is negligible and quasi-Fermi levels are pinned to the terminals (phi_n = V_R,
    phi_p = 0). Solving the 2D nonlinear Poisson equation avoids Bernoulli overflow at
    kilovolt biases and runs ~50x faster than coupled 3-equation drift-diffusion.
    """
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    from simtcad.device.solver2d import DeviceSolver2D, SolverConfig

    mdl = sic_model(model, T)
    s = DeviceSolver2D(mesh, config=SolverConfig(ptc_fallback=False))
    s.solve_equilibrium({k: 0.0 for k in mesh.contacts})
    vt = s.V_T
    nx, ny = mesh.nx, mesh.ny
    n_nodes = s.n_nodes
    semi_2d = s.is_semi.reshape(ny, nx)

    # Assemble constant finite-volume Laplacian L (eps * w / d) once
    # Using s.pois_edge_u, v, g (or assemble directly from mesh cells)
    dx = np.diff(mesh.x)
    dy = np.diff(mesh.y)
    L = lil_matrix((n_nodes, n_nodes), dtype=np.float64)
    vol = np.zeros(n_nodes, dtype=np.float64)
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            reg = int(mesh.cell_region[iy, ix])
            eps = s.region_materials[reg].eps_rel * EPS_0
            hx, hy = dx[ix], dy[iy]
            n00 = iy * nx + ix
            n10 = n00 + 1
            n01 = n00 + nx
            n11 = n01 + 1
            gx = eps * (0.5 * hy) / hx
            gy = eps * (0.5 * hx) / hy
            for a, b, g in ((n00, n10, gx), (n01, n11, gx), (n00, n01, gy), (n10, n11, gy)):
                L[a, a] += g
                L[b, b] += g
                L[a, b] -= g
                L[b, a] -= g
            qa = 0.25 * hx * hy
            if s.region_materials[reg].is_semiconductor:
                vol[n00] += qa; vol[n10] += qa; vol[n01] += qa; vol[n11] += qa
    L_csr = L.tocsr()

    dir_mask = s.psi_dirichlet_mask.copy()
    free_mask = ~dir_mask
    is_semi = s.is_semi
    Nd_net = mesh.net_doping.ravel().copy()
    # Reference equilibrium potential where n = ni*exp((psi - psi_i)/vt) -> use n_eq_neutral, p_eq_neutral
    # At equilibrium (V=0), n = ni * exp((psi - psi_i)/vt). Here psi_i = psi_eq_neutral - vt*ln(n_eq/ni) for n-type.
    ni = np.maximum(s.node_ni, 1e-30)
    # Exact intrinsic level psi_i at each semiconductor node from material Ec0:
    psi_i = s._E_c0_base - 0.5 * s.node_Eg - 0.5 * vt * np.log(np.maximum(s.node_Nc, 1.0) / np.maximum(s.node_Nv, 1.0))
    fixed_q = s.fixed_charge_full.copy()

    def solve_v(V_rev: float, psi_init: np.ndarray) -> tuple[np.ndarray, bool]:
        biases = {k: 0.0 for k in mesh.contacts}
        if fixed_biases:
            biases.update(fixed_biases)
        for c in high_contacts:
            biases[c] = V_rev
        psi_bc, _, _ = s._contact_dirichlet_values(biases)
        psi = psi_init.copy()
        psi[dir_mask] = psi_bc[dir_mask]
        # Pin phi_n to V_rev in the n-drift/drain, but keep grounded n+ source at 0 V
        phi_n = np.full(n_nodes, V_rev, dtype=np.float64)
        if 'source' in mesh.contacts:
            # Grounded n+ source pocket sits near the top (above the p-well bottom)
            _, Y_flat = np.meshgrid(mesh.x, mesh.y)
            y_top_cut = float(mesh.y[0] + 0.5 * (mesh.y[-1] - mesh.y[0]))
            src_pocket = (Y_flat.ravel() >= y_top_cut) & (Nd_net > 5.0e17)
            phi_n[src_pocket] = 0.0
        phi_p = np.zeros(n_nodes, dtype=np.float64)
        # Physical bounds on psi in semiconductor (neutrality ceiling ~ 2e19 cm^-3)
        psi_hi = psi_i + phi_n + vt * np.log(2.0e19 / ni)
        psi_lo = psi_i + phi_p - vt * np.log(2.0e19 / ni)
        for it in range(60):
            arg_n = np.clip((psi - psi_i - phi_n) / vt, -200.0, 65.0)
            arg_p = np.clip((phi_p - psi + psi_i) / vt, -200.0, 65.0)
            n = np.where(is_semi, ni * np.exp(arg_n), 0.0)
            p = np.where(is_semi, ni * np.exp(arg_p), 0.0)
            rho = Q_E * vol * (p - n + Nd_net) + fixed_q
            drho_dpsi = -Q_E * vol * (p + n) / vt
            F = L_csr @ psi - rho
            F[dir_mask] = 0.0
            f_cur = float(np.linalg.norm(F[free_mask], ord=np.inf))
            if f_cur < 1e-18:
                return psi, True
            J = L_csr.copy()
            J.setdiag(J.diagonal() - drho_dpsi)
            J_free = J[free_mask][:, free_mask]
            dpsi_free = spsolve(J_free, -F[free_mask])
            dpsi = np.zeros(n_nodes, dtype=np.float64)
            dpsi[free_mask] = dpsi_free
            max_d = float(np.max(np.abs(dpsi)))
            if max_d < 1e-5:
                psi += dpsi
                psi[dir_mask] = psi_bc[dir_mask]
                return psi, True
            # Clamp semiconductor potential inside physical carrier bounds, then backtrack if needed
            psi_step = psi + dpsi
            psi_step = np.where(is_semi & free_mask, np.clip(psi_step, psi_lo, psi_hi), psi_step)
            dpsi_c = psi_step - psi
            alpha = 1.0
            for _ in range(10):
                psi_try = psi + alpha * dpsi_c
                psi_try[dir_mask] = psi_bc[dir_mask]
                an = np.clip((psi_try - psi_i - phi_n) / vt, -200.0, 65.0)
                ap = np.clip((phi_p - psi_try + psi_i) / vt, -200.0, 65.0)
                nt = np.where(is_semi, ni * np.exp(an), 0.0)
                pt = np.where(is_semi, ni * np.exp(ap), 0.0)
                Ft = L_csr @ psi_try - (Q_E * vol * (pt - nt + Nd_net) + fixed_q)
                Ft[dir_mask] = 0.0
                if float(np.linalg.norm(Ft[free_mask], ord=np.inf)) < f_cur or alpha <= 2e-3:
                    psi = psi_try
                    break
                alpha *= 0.5
        return psi, False

    psi_cur = s.psi.copy()
    Vs, Is, Es_pk = [0.0], [0.0], [0.0]
    prev_v, prev_I, bv = 0.0, 0.0, None
    v = 0.0
    step = dv
    while v < v_max - 1e-12:
        target = min(v + step, v_max)
        psi_next, ok = solve_v(target, psi_cur)
        if not ok:
            step *= 0.5
            if step < 1.0:
                break
            continue
        psi_cur = psi_next
        v = target
        step = min(dv, step * 1.5)
        psi_2d = psi_cur.reshape(ny, nx)
        dpsi_dy, dpsi_dx = np.gradient(psi_2d, mesh.y, mesh.x)
        Emag = np.hypot(-dpsi_dx, -dpsi_dy)
        best_I, best_E = 0.0, 0.0
        for ix in range(nx):
            mask = semi_2d[:, ix]
            if np.count_nonzero(mask) < 4:
                continue
            Es = Emag[mask, ix]
            ep = float(np.max(Es))
            if ep > best_E:
                best_E = ep
            ii = ionization_integrals(mesh.y[mask], Es, mdl)['I']
            if ii > best_I:
                best_I = ii
        if allow_horizontal_trace:
            for iy in range(ny):
                mask = semi_2d[iy, :]
                if np.count_nonzero(mask) < 4:
                    continue
                ii = ionization_integrals(mesh.x[mask], Emag[iy, mask], mdl)['I']
                if ii > best_I:
                    best_I = ii
        Vs.append(v)
        Is.append(best_I)
        Es_pk.append(best_E)
        if prev_I < 1.0 <= best_I:
            f = (1.0 - prev_I) / (best_I - prev_I)
            bv = float(prev_v + f * (v - prev_v))
            break
        prev_v, prev_I = v, best_I
    psi_2d = psi_cur.reshape(ny, nx)
    dpsi_dy, dpsi_dx = np.gradient(psi_2d, mesh.y, mesh.x)
    Emag_last = np.hypot(-dpsi_dx, -dpsi_dy)
    return {
        'bv': bv, 'voltage': np.asarray(Vs), 'integral': np.asarray(Is),
        'e_peak': np.asarray(Es_pk), 'v_last': v, 'model': mdl.label,
        'psi': psi_2d, 'Emag': Emag_last,
    }
