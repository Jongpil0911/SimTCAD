"""Analytic semiconductor device models (Shockley diode, long-channel MOSFET) and metric extraction."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from simtcad.constants import Q_E, MaterialParams


def shockley_diode_current(
    Va: np.ndarray | float,
    Na: float,
    Nd: float,
    L_p: float,
    L_n: float,
    area_cm2: float,
    mat: MaterialParams | None = None,
    mu_n: float | None = None,
    mu_p: float | None = None,
) -> np.ndarray:
    """Short-base / finite-length Shockley PN diode I-V equation [A].

    Uses finite neutral region lengths W_p, W_n corrected by depletion widths W_dep(V)
    with diffusion lengths L_diff = sqrt(D * tau) when SRH is finite:
      J_0 = q * ni^2 * [ (D_p / (N_D * L_eff_p)) + (D_n / (N_A * L_eff_n)) ]
      L_eff = L_diff * tanh(W_neutral / L_diff)
    """
    mat = mat or MaterialParams()
    vt = mat.V_T
    mn = mat.mu_n0 if mu_n is None else mu_n
    mp = mat.mu_p0 if mu_p is None else mu_p
    Dn = mn * vt
    Dp = mp * vt
    Ln_diff = np.sqrt(Dn * mat.tau_n)
    Lp_diff = np.sqrt(Dp * mat.tau_p)

    Va_arr = np.asarray(Va, dtype=np.float64)
    Vbi = vt * np.log((Na * Nd) / (mat.ni * mat.ni))
    V_eff = np.maximum(Vbi - Va_arr, 0.05)
    W_dep = np.sqrt((2.0 * mat.eps_si / Q_E) * ((Na + Nd) / (Na * Nd)) * V_eff)
    xp = W_dep * (Nd / (Na + Nd))
    xn = W_dep * (Na / (Na + Nd))

    Wp_neut = np.maximum(L_p - xp, 1e-6)
    Wn_neut = np.maximum(L_n - xn, 1e-6)

    Leff_n = Ln_diff * np.tanh(Wp_neut / Ln_diff)
    Leff_p = Lp_diff * np.tanh(Wn_neut / Lp_diff)

    J0 = Q_E * (mat.ni ** 2) * (Dp / (Nd * Leff_p) + Dn / (Na * Leff_n))
    return area_cm2 * J0 * np.expm1(np.clip(Va_arr / vt, -40.0, 40.0))


def extract_diode_ideality(
    Va: np.ndarray,
    I_abs: np.ndarray,
    v_min: float = 0.15,
    v_max: float = 0.50,
    mat: MaterialParams | None = None,
) -> tuple[float, float]:
    """Extract diode ideality factor n and saturation current I0 from semi-log forward I-V."""
    mat = mat or MaterialParams()
    mask = (Va >= v_min) & (Va <= v_max) & (I_abs > 1e-30)
    if np.count_nonzero(mask) < 2:
        return float("nan"), float("nan")
    v_fit = Va[mask]
    lnI = np.log(I_abs[mask])
    slope, intercept = np.polyfit(v_fit, lnI, 1)
    ideality = 1.0 / (slope * mat.V_T)
    I0 = float(np.exp(intercept))
    return float(ideality), I0


def mosfet_analytic_vth(
    Na: float,
    t_ox_cm: float,
    workfunction_shift: float = 0.0,
    mat: MaterialParams | None = None,
) -> float:
    """Classical long-channel MOSFET threshold voltage V_th = V_FB + 2*phi_F + Q_dep / C_ox.

    Here workfunction_shift is Phi_gate relative to intrinsic Si (Phi_m - (chi_Si + Eg/2)),
    so V_FB = workfunction_shift - phi_F and V_th = workfunction_shift + phi_F + Q_dep / C_ox.
    For a midgap gate (workfunction_shift = 0.0), V_FB = -phi_F; for n+ poly-Si, workfunction_shift = -0.56 V.
    """
    mat = mat or MaterialParams()
    phi_F = mat.V_T * np.log(Na / mat.ni)
    C_ox = mat.eps_ox / t_ox_cm
    Q_dep = np.sqrt(2.0 * mat.eps_si * Q_E * Na * (2.0 * phi_F))
    V_fb = workfunction_shift - phi_F
    return float(V_fb + 2.0 * phi_F + Q_dep / C_ox)


def mosfet_square_law(
    Vg: np.ndarray | float,
    Vd: np.ndarray | float,
    W_cm: float,
    L_cm: float,
    t_ox_cm: float,
    Na: float,
    mu_eff: float,
    workfunction_shift: float = 0.0,
    vth_override: float | None = None,
    lambda_clm: float = 0.0,
    mat: MaterialParams | None = None,
) -> np.ndarray:
    """Shichman-Hodges / square-law long-channel n-MOSFET drain current [A]."""
    mat = mat or MaterialParams()
    C_ox = mat.eps_ox / t_ox_cm
    Vth = mosfet_analytic_vth(Na, t_ox_cm, workfunction_shift, mat) if vth_override is None else vth_override
    k = mu_eff * C_ox * (W_cm / L_cm)

    Vg_a, Vd_a = np.broadcast_arrays(np.asarray(Vg, dtype=np.float64), np.asarray(Vd, dtype=np.float64))
    Vov = np.maximum(Vg_a - Vth, 0.0)
    lin = Vd_a < Vov
    Id_lin = k * (Vov * Vd_a - 0.5 * Vd_a * Vd_a)
    Id_sat = 0.5 * k * (Vov * Vov) * (1.0 + lambda_clm * np.maximum(Vd_a - Vov, 0.0))
    return np.where(Vov <= 0.0, 0.0, np.where(lin, Id_lin, Id_sat))


@dataclass
class MOSFETMetrics:
    """Extracted MOSFET electrical figures of merit from an Id-Vg transfer curve."""

    vth_extrap: float      # Linear-extrapolation Vth [V]
    vth_const_curr: float  # Constant-current Vth at Id = 1e-7 * (W/L) A [V]
    ss_mv_dec: float       # Subthreshold swing [mV/decade]
    i_on: float            # On-state current at max Vg [A]
    i_off: float           # Off-state current at min Vg [A]
    ion_ioff_ratio: float  # I_on / I_off


def extract_mosfet_metrics(
    Vg: np.ndarray,
    Id: np.ndarray,
    Vd: float,
    W_cm: float = 1.0,
    L_cm: float = 1e-4,
) -> MOSFETMetrics:
    """Extract Vth (linear extrapolation + constant current), SS, and Ion/Ioff."""
    Vg = np.asarray(Vg, dtype=np.float64)
    Id = np.abs(np.asarray(Id, dtype=np.float64))

    # 1) Linear extrapolation at peak transconductance gm = dId/dVg
    gm = np.gradient(Id, Vg)
    i_peak = int(np.argmax(gm))
    if gm[i_peak] > 0:
        vth_extrap = float(Vg[i_peak] - Id[i_peak] / gm[i_peak] - 0.5 * Vd)
    else:
        vth_extrap = float("nan")

    # 2) Constant current Vth at I_crit = 1e-7 * (W/L)
    i_crit = 1.0e-7 * (W_cm / L_cm)
    vth_cc = float("nan")
    for k in range(Vg.size - 1):
        if Id[k] <= i_crit <= Id[k + 1] and Id[k] > 0 and Id[k + 1] > 0:
            t = (np.log10(i_crit) - np.log10(Id[k])) / (np.log10(Id[k + 1]) - np.log10(Id[k]))
            vth_cc = float(Vg[k] + t * (Vg[k + 1] - Vg[k]))
            break

    # 3) Minimum subthreshold swing in the subthreshold region (Id < 1e-6 * max(Id))
    ss_vals = []
    id_max = float(np.max(Id))
    for k in range(Vg.size - 1):
        if 1e-18 < Id[k] < Id[k + 1] < 1e-2 * id_max:
            dlog = np.log10(Id[k + 1]) - np.log10(Id[k])
            if dlog > 0.05:
                ss_vals.append(1000.0 * (Vg[k + 1] - Vg[k]) / dlog)
    ss = float(np.min(ss_vals)) if ss_vals else float("nan")

    i_on = float(Id[-1])
    i_off = float(max(Id[0], 1e-30))
    return MOSFETMetrics(
        vth_extrap=vth_extrap,
        vth_const_curr=vth_cc,
        ss_mv_dec=ss,
        i_on=i_on,
        i_off=i_off,
        ion_ioff_ratio=i_on / i_off,
    )


@dataclass
class HEMTMetrics:
    """Extracted AlGaN/GaN HEMT electrical figures of merit from an Id-Vg transfer curve."""

    vth_max_gm: float          # Peak-gm tangent linear extrapolation Vth [V]
    vth_const_curr: float      # Constant-current Vth at I_crit (default 1 mA/mm) [V]
    gm_max_ms_mm: float        # Peak transconductance [mS/mm]
    id_max_a_mm: float         # Maximum drain current [A/mm]
    ss_mv_dec: float           # Minimum subthreshold swing [mV/decade]
    ion_ioff_ratio: float      # I_on / I_off


def extract_hemt_metrics(
    Vg: np.ndarray,
    Id_A: np.ndarray,
    Vd: float = 0.1,
    W_cm: float = 1.0,
    i_crit_a_per_mm: float = 1.0e-3,
) -> HEMTMetrics:
    """Extract GaN HEMT Vth (peak-gm extrapolation & constant-current), gm_max, and SS.

    Id_A is total drain current [A] for width W_cm [cm]; converted internally to A/mm
    (for W_cm = 1.0 cm = 10 mm, Id [A/mm] = Id [A] / 10).
    """
    Vg_a = np.asarray(Vg, dtype=np.float64)
    Id_mm = np.abs(np.asarray(Id_A, dtype=np.float64)) / (W_cm * 10.0)
    # Sort in ascending Vg order so gradients and crossings are consistent even for 0 -> -6 V sweeps
    order = np.argsort(Vg_a)
    Vg_s = Vg_a[order]
    Id_s = Id_mm[order]

    gm = np.gradient(Id_s, Vg_s)  # [S/mm]
    i_peak = int(np.argmax(gm))
    gm_max = float(gm[i_peak])
    if gm_max > 0.0:
        # Standard HEMT peak-gm tangent intercept (apply -0.5*Vd only in deep linear regime Vd <= 0.2 V)
        vd_corr = 0.5 * Vd if abs(Vd) <= 0.2 else 0.0
        vth_gm = float(Vg_s[i_peak] - Id_s[i_peak] / gm_max - vd_corr)
    else:
        vth_gm = float("nan")

    # Constant-current Vth at i_crit_a_per_mm (default 1 mA/mm)
    vth_cc = float("nan")
    for k in range(Vg_s.size - 1):
        if Id_s[k] <= i_crit_a_per_mm <= Id_s[k + 1] and Id_s[k] > 0.0 and Id_s[k + 1] > 0.0:
            t = (np.log10(i_crit_a_per_mm) - np.log10(Id_s[k])) / (
                np.log10(Id_s[k + 1]) - np.log10(Id_s[k])
            )
            vth_cc = float(Vg_s[k] + t * (Vg_s[k + 1] - Vg_s[k]))
            break

    # Subthreshold swing [mV/dec]
    ss_vals = []
    id_max = float(np.max(Id_s))
    for k in range(Vg_s.size - 1):
        if 1e-18 < Id_s[k] < Id_s[k + 1] < 0.05 * id_max:
            dlog = np.log10(Id_s[k + 1]) - np.log10(Id_s[k])
            if dlog > 0.05:
                ss_vals.append(1000.0 * (Vg_s[k + 1] - Vg_s[k]) / dlog)
    ss = float(np.min(ss_vals)) if ss_vals else float("nan")

    i_on = float(Id_s[-1])
    i_off = float(max(Id_s[0], 1e-30))
    return HEMTMetrics(
        vth_max_gm=vth_gm,
        vth_const_curr=vth_cc,
        gm_max_ms_mm=gm_max * 1.0e3,
        id_max_a_mm=id_max,
        ss_mv_dec=ss,
        ion_ioff_ratio=i_on / i_off,
    )
