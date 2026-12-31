"""Analytic electrostatics and quantum scaling formulas for FinFET and GAA MOSFETs.

All equations are implemented from primary peer-reviewed literature (docs/refs/finfet.bib):
- Yan, Ourmazd & Lee (IEEE TED 1992): double-gate natural length.
- Suzuki et al. (IEEE TED 1993): parabolic-potential double-gate natural length.
- Auth & Plummer (IEEE EDL 1997): cylindrical surrounding-gate (GAA) natural length.
- Lee, Yun, Yu, Park & Colinge (Solid-State Electron. 2007): tri-gate / rectangular GAA effective lambda.
- Trivedi & Fossum (IEEE EDL 2005): quantum Vth shift in undoped thin-body multi-gate channels.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from simtcad.constants import Q_E

HBAR: float = 1.054571817e-34  # Reduced Planck constant [J*s]
M_0: float = 9.1093837015e-31  # Free electron mass [kg]

# Default Si / SiO2 relative permittivities
EPS_SI_REL = 11.7
EPS_OX_REL = 3.9

# First zero of Bessel function J_0(x) for cylindrical quantum well
J01_BESSEL = 2.4048255576957727


def natural_length_dg(
    t_si_nm: float,
    t_ox_nm: float,
    eps_si: float = EPS_SI_REL,
    eps_ox: float = EPS_OX_REL,
    model: str = "suzuki",
) -> float:
    """Double-gate natural length lambda_DG [nm].

    Parameters
    ----------
    model : {"yan", "suzuki"}
        - "yan" (Yan, Ourmazd & Lee 1992): sqrt((eps_si / (2*eps_ox)) * t_si * t_ox)
        - "suzuki" (Suzuki et al. 1993): sqrt((eps_si / (2*eps_ox)) * t_si * t_ox * (1 + eps_ox*t_si/(4*eps_si*t_ox)))
    """
    t_si = float(t_si_nm)
    t_ox = float(t_ox_nm)
    base = (eps_si / (2.0 * eps_ox)) * t_si * t_ox
    if model == "yan":
        return float(np.sqrt(base))
    if model == "suzuki":
        return float(np.sqrt(base * (1.0 + (eps_ox * t_si) / (4.0 * eps_si * t_ox))))
    raise ValueError(f"Unknown DG natural length model: {model!r}")


def natural_length_sg(
    t_si_nm: float,
    t_ox_nm: float,
    eps_si: float = EPS_SI_REL,
    eps_ox: float = EPS_OX_REL,
) -> float:
    """Single-gate SOI natural length lambda_SG [nm] (Yan, Ourmazd & Lee 1992)."""
    return float(np.sqrt((eps_si / eps_ox) * float(t_si_nm) * float(t_ox_nm)))


def natural_length_gaa_cylindrical(
    d_nw_nm: float,
    t_ox_nm: float,
    eps_si: float = EPS_SI_REL,
    eps_ox: float = EPS_OX_REL,
) -> float:
    """Cylindrical GAA nanowire natural length lambda_GAA [nm] (Auth & Plummer 1997, Eq. 5)."""
    d = float(d_nw_nm)
    t_ox = float(t_ox_nm)
    num = 2.0 * eps_si * d * d * np.log(1.0 + 2.0 * t_ox / d) + eps_ox * d * d
    return float(np.sqrt(num / (16.0 * eps_ox)))


def natural_length_gaa_rect(
    w_nm: float,
    h_nm: float,
    t_ox_nm: float,
    eps_si: float = EPS_SI_REL,
    eps_ox: float = EPS_OX_REL,
    model: str = "suzuki",
) -> float:
    """Rectangular GAA nanosheet/nanowire natural length [nm] via 2D separation of variables."""
    lw = natural_length_dg(w_nm, t_ox_nm, eps_si=eps_si, eps_ox=eps_ox, model=model)
    lh = natural_length_dg(h_nm, t_ox_nm, eps_si=eps_si, eps_ox=eps_ox, model=model)
    return float(1.0 / np.sqrt(1.0 / (lw * lw) + 1.0 / (lh * lh)))


def natural_length_trigate(
    w_fin_nm: float,
    h_fin_nm: float,
    t_ox_nm: float,
    eps_si: float = EPS_SI_REL,
    eps_ox: float = EPS_OX_REL,
    model: str = "suzuki",
) -> float:
    """Tri-gate FinFET natural length [nm] combining DG (width) and SG (height) control."""
    lw = natural_length_dg(w_fin_nm, t_ox_nm, eps_si=eps_si, eps_ox=eps_ox, model=model)
    lh = natural_length_sg(h_fin_nm, t_ox_nm, eps_si=eps_si, eps_ox=eps_ox)
    return float(1.0 / np.sqrt(1.0 / (lw * lw) + 1.0 / (lh * lh)))


def analytic_quantum_dvth(
    w_nm: float,
    h_nm: float | None = None,
    shape: str = "dg",
    m_eff_w: float = 0.19,
    m_eff_h: float = 0.19,
) -> float:
    """Analytic ground-state subband quantum Vth shift [V] for an undoped thin-body channel.

    Based on particle-in-a-box confinement (Trivedi & Fossum 2005; Baccarani & Reggiani 1999):
      - "dg" (1D confinement across width W):  dE0 = hbar^2 * pi^2 / (2 * m_w * W^2)
      - "rect" (2D box W x H):                 dE0 = (hbar^2 * pi^2 / 2) * (1/(m_w W^2) + 1/(m_h H^2))
      - "cyl" (cylindrical wire diameter W):   dE0 = hbar^2 * j_{0,1}^2 / (2 * m_w * (W/2)^2)

    Uses SI constants (HBAR [J s], M_0 [kg], Q_E [C], W [m]) -> returns delta_Vth = dE0 / q [V].
    """
    w_m = float(w_nm) * 1e-9
    mw = float(m_eff_w) * M_0
    shape_norm = shape.strip().lower()
    if shape_norm in {"dg", "1d", "fin"}:
        dE_J = (HBAR * np.pi) ** 2 / (2.0 * mw * w_m * w_m)
    elif shape_norm in {"rect", "2d", "nanosheet", "finfet"}:
        h_m = (float(w_nm) if h_nm is None else float(h_nm)) * 1e-9
        mh = float(m_eff_h) * M_0
        dE_J = 0.5 * (HBAR * np.pi) ** 2 * (1.0 / (mw * w_m * w_m) + 1.0 / (mh * h_m * h_m))
    elif shape_norm in {"cyl", "cylindrical", "wire"}:
        r_m = 0.5 * w_m
        dE_J = (HBAR * J01_BESSEL) ** 2 / (2.0 * mw * r_m * r_m)
    else:
        raise ValueError(f"Unknown confinement shape: {shape!r}")
    return float(dE_J / Q_E)


@dataclass
class MultiGateMetrics:
    vth_low: float        # Vth [V] at low Vd (constant-current criterion)
    vth_high: float       # Vth [V] at high Vd
    dibl_mv_per_v: float  # DIBL = (Vth_low - Vth_high) / (Vd_high - Vd_low) * 1000 [mV/V]
    ss_low_mv_dec: float  # Subthreshold swing [mV/dec] at low Vd
    ss_high_mv_dec: float # Subthreshold swing [mV/dec] at high Vd
    i_on_a: float         # On-current [A] at highest Vg, high Vd
    i_off_a: float        # Off-current [A] at Vg=0 (or lowest Vg), high Vd
    id_threshold_a: float # Constant-current threshold used for Vth [A]


def _interp_vth_const_current(vg: np.ndarray, id_abs: np.ndarray, i_th: float) -> float:
    """Log-linear interpolation of Vth where |Id| crosses i_th."""
    log_i = np.log10(np.maximum(id_abs, 1e-30))
    log_th = np.log10(max(i_th, 1e-30))
    for k in range(len(vg) - 1):
        if (log_i[k] <= log_th <= log_i[k + 1]) or (log_i[k] >= log_th >= log_i[k + 1]):
            denom = log_i[k + 1] - log_i[k]
            if abs(denom) < 1e-15:
                return float(vg[k])
            frac = (log_th - log_i[k]) / denom
            return float(vg[k] + frac * (vg[k + 1] - vg[k]))
    # Fallback: closest point
    idx = int(np.argmin(np.abs(log_i - log_th)))
    return float(vg[idx])


def _extract_ss_mv_dec(vg: np.ndarray, id_abs: np.ndarray, i_min: float = 1e-14, i_max_frac: float = 1e-2) -> float:
    """Extract subthreshold swing [mV/dec] in the clean exponential subthreshold window."""
    imax = float(np.max(id_abs))
    hi_cut = max(imax * i_max_frac, i_min * 1e3)
    ss_vals = []
    for k in range(len(vg) - 1):
        i0, i1 = float(id_abs[k]), float(id_abs[k + 1])
        dv = float(vg[k + 1] - vg[k])
        if dv <= 0.0 or i1 <= i0 * 1.05:
            continue
        if i0 >= i_min and i1 <= hi_cut:
            dlog = np.log10(i1 / i0)
            if dlog > 1e-6:
                ss_vals.append(1e3 * dv / dlog)
    if not ss_vals:
        # Fallback: minimum positive slope above noise floor
        for k in range(len(vg) - 1):
            i0, i1 = float(id_abs[k]), float(id_abs[k + 1])
            dv = float(vg[k + 1] - vg[k])
            if dv > 0.0 and i1 > i0 * 1.02 and i0 > 1e-20:
                ss_vals.append(1e3 * dv / np.log10(i1 / i0))
    return float(np.min(ss_vals)) if ss_vals else float("nan")


def extract_multigate_metrics(
    vg: np.ndarray,
    id_low: np.ndarray,
    id_high: np.ndarray,
    vd_low: float,
    vd_high: float,
    w_eff_cm: float,
    L_gate_cm: float,
    i_th_norm_a: float = 1.0e-7,
) -> MultiGateMetrics:
    """Extract Vth, SS, DIBL, Ion, Ioff from low-Vd and high-Vd Id-Vg sweeps.

    Constant-current threshold follows standard compact-model convention:
      I_th = i_th_norm_a * (W_eff / L_gate)  [A]  (default 100 nA * W_eff / L_gate).
    """
    vg_arr = np.asarray(vg, dtype=np.float64)
    il = np.abs(np.asarray(id_low, dtype=np.float64))
    ih = np.abs(np.asarray(id_high, dtype=np.float64))
    i_th = float(i_th_norm_a * (w_eff_cm / max(L_gate_cm, 1e-12)))

    vth_l = _interp_vth_const_current(vg_arr, il, i_th)
    vth_h = _interp_vth_const_current(vg_arr, ih, i_th)
    dibl = 1e3 * (vth_l - vth_h) / max(float(vd_high - vd_low), 1e-12)
    ss_l = _extract_ss_mv_dec(vg_arr, il)
    ss_h = _extract_ss_mv_dec(vg_arr, ih)

    idx_off = int(np.argmin(np.abs(vg_arr - 0.0)))
    return MultiGateMetrics(
        vth_low=vth_l,
        vth_high=vth_h,
        dibl_mv_per_v=float(dibl),
        ss_low_mv_dec=ss_l,
        ss_high_mv_dec=ss_h,
        i_on_a=float(ih[-1]),
        i_off_a=float(ih[idx_off]),
        id_threshold_a=i_th,
    )
