"""Non-volatile memory cells: floating-gate (FLOTOX/flash) and charge-trap (SONOS).

Clean-room implementation from published device physics:

* M. Lenzlinger and E. H. Snow, "Fowler-Nordheim tunneling into thermally
  grown SiO2", J. Appl. Phys. 40, 278 (1969), DOI 10.1063/1.1657043:
  FN tunnel current J = A E^2 exp(-B/E); the trapezoidal-barrier
  (direct-tunneling) correction for thin oxides is taken from the existing
  gate-tunneling module simtcad.device.tunneling.
* A. Kolodny, S. T. K. Nieh, B. Eitan and J. Shappir, "Analysis and
  modeling of floating-gate EEPROM cells", IEEE Trans. Electron Devices
  33, 835 (1986), DOI 10.1109/T-ED.1986.22576: capacitive coupling ratios,
  floating-gate charge balance and the closed-form WRITE/ERASE
  threshold-versus-time solution (their Eqs. 3', 7, 10-14).
* SONOS: a single-sheet nitride trap model with tunnel-oxide injection
  (modified FN / direct tunneling), trap saturation and thermal emission;
  retention by Arrhenius thermal emission.

UNVALIDATED against literature: SonosCell (charge-trap programming/erase) and
RetentionModel (Arrhenius charge retention). Their predictions are not published
by default.

Units: cm, V, C, s, K unless a name carries a unit suffix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from simtcad.constants import EPS_0, Q_E
from simtcad.device.tunneling import FNParams, fn_constants, oxide_tunnel_current

K_B_EV = 8.617333262e-5  # eV/K
M0_KG = 9.1093837015e-31  # kg
HBAR_J_S = 1.054571817e-34  # J*s
TEN_YEARS_S = 10.0 * 365.25 * 86400.0


def fn_current_analytic(E_ox, A: float, B: float):
    """Plain FN formula J = A E^2 exp(-B/E), E in V/cm, J in A/cm^2."""
    E = np.maximum(np.abs(np.asarray(E_ox, dtype=float)), 1.0)
    return A * E ** 2 * np.exp(-B / E)


def tunnel_current_density(
    V_tun: float,
    t_ox_cm: float,
    prm: FNParams = FNParams(),
    carrier: str = "electron",
    coeffs: tuple[float, float] | None = None,
    direct_tunneling: bool = True,
) -> float:
    """Signed tunnel current density [A/cm^2] for oxide voltage V_tun [V].

    The sign of the result follows the sign of V_tun (positive: gate side
    positive, electrons flow from the substrate side toward the gate side).
    ``coeffs`` optionally overrides (A, B) with published FN coefficients; the
    trapezoidal-barrier correction is then applied below the barrier voltage.
    """
    if t_ox_cm <= 0:
        return 0.0
    E = V_tun / t_ox_cm
    if abs(E) < 1.0e3:
        return 0.0
    if coeffs is None:
        if direct_tunneling:
            J = float(oxide_tunnel_current(np.array([E]), t_ox_cm, prm, carrier)[0])
        else:
            from simtcad.device.tunneling import fowler_nordheim_current
            J = float(fowler_nordheim_current(np.array([E]), prm, carrier)[0])
        return math.copysign(J, E)
    A, B = coeffs
    Ea = abs(E)
    J = A * Ea ** 2 * math.exp(-B / Ea)
    if direct_tunneling:
        phi = prm.barrier_eV if carrier == "electron" else prm.barrier_h_eV
        Vox = Ea * t_ox_cm
        if Vox < phi:
            J = A * Ea ** 2 * math.exp(-(B / Ea) * (1.0 - (1.0 - Vox / phi) ** 1.5))
    return math.copysign(J, E)


@dataclass
class FloatingGateCell:
    """Capacitive floating-gate cell with FN/DT tunnelling through the tunnel oxide.

    Capacitances are totals for the cell [F] (Kolodny et al. 1986 notation):
    ``c_pp`` control-gate/floating-gate (interpoly), ``c_tun`` floating-gate to
    the tunnel region (drain overlap in FLOTOX), ``c_gox`` floating gate to the
    rest of the channel/substrate.  ``tunnel_terminal`` selects which terminal
    lies under the tunnel oxide ("drain" for FLOTOX, "channel").
    """

    c_pp: float = 7.0e-14
    c_tun: float = 1.0e-14
    c_gox: float = 2.0e-14
    t_tun_cm: float = 12.0e-7
    a_tun_cm2: float = 2.0e-8
    vti: float = 0.0            # neutral-cell threshold [V]
    vt_init: float = 0.0        # threshold at t = 0 [V]
    tunnel_terminal: str = "drain"
    fn: FNParams = field(default_factory=FNParams)
    fn_coeffs: tuple[float, float] | None = None   # published (A, B) override
    direct_tunneling: bool = True

    @property
    def c_total(self) -> float:
        return self.c_pp + self.c_tun + self.c_gox

    @property
    def k_w(self) -> float:
        """Gate coupling ratio K_w = C_pp / C_total (Kolodny Eq. 4)."""
        return self.c_pp / self.c_total

    @property
    def k_e(self) -> float:
        """Drain coupling ratio K_e = 1 - C_tun / C_total (Kolodny Eq. 6)."""
        return 1.0 - self.c_tun / self.c_total

    @property
    def alpha_g(self) -> float:
        """Gate coupling ratio (alias of K_w)."""
        return self.k_w

    def charge_from_vt(self, vt: float) -> float:
        """Floating-gate charge Q_fg [C] for threshold vt (Kolodny Eq. 7: dVt = -Q_fg/C_pp)."""
        return -(vt - self.vti) * self.c_pp

    def vt_from_charge(self, q_fg: float) -> float:
        return self.vti - q_fg / self.c_pp

    def tunnel_voltage(self, q_fg: float, vg: float = 0.0, vd: float = 0.0,
                       vb: float = 0.0, mode: str = "write") -> float:
        """Voltage across the tunnel oxide [V] (positive = FG side positive).

        Write (Kolodny Eq. 3'): V_tun = K_w Vg + Q_fg / C_total, channel/drain grounded.
        Erase (drain pulsed, gate and substrate grounded): the tunnel oxide lies
        over the drain, V_tun = V_fg - Vd = -(K_e Vd) + Q_fg / C_total.
        """
        ct = self.c_total
        v_fg = (self.c_pp * vg + self.c_gox * vb + self.c_tun * vd + q_fg) / ct
        if mode == "write":
            v_ref = vd if self.tunnel_terminal == "drain" else vb
            return v_fg - v_ref
        return v_fg - vd

    def tunnel_current(self, v_tun: float) -> float:
        """Signed electron tunnel current density [A/cm^2]."""
        return tunnel_current_density(v_tun, self.t_tun_cm, self.fn, "electron",
                                      self.fn_coeffs, self.direct_tunneling)

    def transient(
        self,
        waveform,
        t_end: float,
        mode: str = "write",
        vt0: float | None = None,
        t_eval=None,
        terminals: dict[str, float] | None = None,
        retention: "RetentionModel | None" = None,
        T: float = 300.0,
    ) -> "MemoryTransient":
        """Integrate dQ_fg/dt = -A_tun J_tun (plus optional retention loss).

        ``waveform`` is a callable t -> V applied to the pulsed terminal
        (gate for write, drain for erase) or a constant.
        """
        wf = waveform if callable(waveform) else (lambda t, v=float(waveform): v)
        term = dict(terminals or {})
        vt_start = self.vt_init if vt0 is None else vt0
        q0 = self.charge_from_vt(vt_start)

        def vtun_of(t, q):
            v = wf(t)
            if mode == "write":
                return self.tunnel_voltage(q, vg=v, vd=term.get("drain", 0.0),
                                           vb=term.get("bulk", 0.0), mode="write")
            return self.tunnel_voltage(q, vg=term.get("gate", 0.0), vd=v,
                                       vb=term.get("bulk", 0.0), mode="erase")

        def rhs(t, y):
            q = y[0]
            J = self.tunnel_current(vtun_of(t, q))
            dq = -self.a_tun_cm2 * J
            if retention is not None:
                dq += -q / retention.tau(T)
            return [dq]

        if t_eval is None:
            t_eval = np.concatenate([[0.0], np.geomspace(max(t_end * 1e-9, 1e-15), t_end, 200)])
        t_eval = np.asarray(t_eval, dtype=float)
        sol = solve_ivp(rhs, (0.0, float(t_end)), [q0], t_eval=t_eval, method="BDF",
                        rtol=1e-8, atol=1e-26)
        if not sol.success:
            raise RuntimeError(f"floating-gate transient failed: {sol.message}")
        q = sol.y[0]
        vt = self.vti - q / self.c_pp
        vtun = np.array([vtun_of(ti, qi) for ti, qi in zip(sol.t, q)])
        return MemoryTransient(t=sol.t, vt=vt, q_fg=q, v_tunnel=vtun, mode=mode)

    def ispp(self, v_start: float, v_step: float, n_pulses: int, t_pulse: float,
             vt0: float | None = None, mode: str = "write") -> dict:
        """Incremental step-pulse programming: pulse k has amplitude v_start + k*v_step."""
        vt = self.vt_init if vt0 is None else vt0
        amps, vts = [], [vt]
        for k in range(n_pulses):
            v = v_start + k * v_step
            r = self.transient(v, t_pulse, mode=mode, vt0=vt, t_eval=np.array([0.0, t_pulse]))
            vt = float(r.vt[-1])
            amps.append(v)
            vts.append(vt)
        vts_a = np.array(vts)
        return {
            "pulse_amplitude": np.array(amps),
            "vt_after_pulse": vts_a[1:],
            "vt_initial": float(vts_a[0]),
            "delta_vt_per_pulse": np.diff(vts_a),
        }

    def program_erase_window(
        self,
        v_pgm: float,
        t_pgm: float,
        v_ers: float,
        t_ers: float,
        vt_init: float | None = None,
    ) -> dict[str, float]:
        """Run one program pulse and one erase pulse and return Vth window metrics."""
        vt0 = self.vt_init if vt_init is None else float(vt_init)
        tr_p = self.transient(v_pgm, t_pgm, mode="write", vt0=vt0, t_eval=np.array([0.0, t_pgm]))
        vt_pgm = float(tr_p.vt[-1])
        if self.tunnel_terminal == "drain":
            tr_e = self.transient(abs(v_ers), t_ers, mode="erase", vt0=vt_pgm, t_eval=np.array([0.0, t_ers]))
        else:
            tr_e = self.transient(-abs(v_ers), t_ers, mode="write", vt0=vt_pgm, t_eval=np.array([0.0, t_ers]))
        vt_ers = float(tr_e.vt[-1])
        window = vt_pgm - vt_ers
        return {
            "vt_pgm": vt_pgm,
            "vt_ers": vt_ers,
            "window_v": window,
            "v_read_v": 0.5 * (vt_pgm + vt_ers),
            "read_margin_v": 0.5 * window,
        }

    def che_gate_current(
        self,
        q_fg: float,
        vg: float,
        vd: float,
        mu_n: float = 300.0,
        w_over_l: float = 1.0,
        phi_b_ev: float = 3.15,
        lambda_e_cm: float = 7.0e-7,
        l_pinch_cm: float = 5.0e-6,
        eta_che: float = 2.0e-3,
        v_sat: float = 1.5,
    ) -> float:
        """Lucky-electron CHE gate injection current [A] (Tam, Ko, Hu 1984).

        Uses velocity-saturated pinch-off voltage V_dsat = V_ov * V_sat / (V_ov + V_sat)
        so high V_g (7-10 V) with V_d = 4-6 V enters drain pinch-off.
        Positive current injects electrons into the FG (dQ_fg/dt = -I_che, raising Vth).
        """
        v_fg = (self.c_pp * vg + self.c_tun * vd + q_fg) / self.c_total
        v_ov = v_fg - self.vti
        if v_ov <= 0.0 or vd <= 0.0:
            return 0.0
        c_ox = 3.9 * EPS_0 / self.t_tun_cm
        v_dsat_vel = (v_ov * v_sat) / (v_ov + v_sat)
        v_dsat = min(v_dsat_vel, vd)
        i_ch = mu_n * c_ox * w_over_l * (v_ov * v_dsat - 0.5 * v_dsat * v_dsat)
        if i_ch <= 0.0:
            return 0.0
        v_pinch = max(vd - v_dsat_vel, 0.0)
        if v_pinch <= 1e-6:
            return 0.0
        e_m = v_pinch / l_pinch_cm
        arg = phi_b_ev / (lambda_e_cm * e_m)
        if arg > 700.0:
            return 0.0
        return float(eta_che * i_ch * math.exp(-arg))

    def che_program_transient(
        self,
        vg: float,
        vd: float,
        t_end: float = 1e-4,
        vt0: float | None = None,
        t_eval=None,
        **che_kwargs,
    ) -> "MemoryTransient":
        """Integrate NOR Flash CHE programming transient dQ_fg/dt = -I_che."""
        vt_start = self.vt_init if vt0 is None else float(vt0)
        q0 = self.charge_from_vt(vt_start)

        def rhs(t, y):
            return [-self.che_gate_current(float(y[0]), vg, vd, **che_kwargs)]

        if t_eval is None:
            t_eval = np.concatenate([[0.0], np.geomspace(max(t_end * 1e-7, 1e-11), t_end, 160)])
        t_eval = np.asarray(t_eval, dtype=float)
        sol = solve_ivp(rhs, (0.0, float(t_end)), [q0], t_eval=t_eval, method="BDF",
                        rtol=1e-8, atol=1e-26)
        if not sol.success:
            raise RuntimeError(f"floating-gate CHE transient failed: {sol.message}")
        q = sol.y[0]
        vt = self.vti - q / self.c_pp
        vtun = np.array([self.tunnel_voltage(qi, vg=vg, vd=vd, mode="write") for qi in q])
        return MemoryTransient(t=sol.t, vt=vt, q_fg=q, v_tunnel=vtun, mode="che")

    def retention_tunnel_out(
        self,
        vt_pgm: float,
        t_end: float = TEN_YEARS_S,
        T: float = 358.15,
        t_eval=None,
        silc_model: "RetentionModel | None" = None,
    ) -> "MemoryTransient":
        """Retention at Vg=Vd=0: self-field direct/FN tunnel-out + optional SILC."""
        if t_eval is None:
            t_eval = np.concatenate([[0.0], np.geomspace(1.0, float(t_end), 160)])
        return self.transient(0.0, t_end, mode="write", vt0=vt_pgm, t_eval=t_eval,
                              retention=silc_model, T=T)

    def time_to_delta_vt(
        self,
        vg: float,
        target_dvt: float,
        t_max: float = 10.0,
        vt0: float | None = None,
    ) -> float:
        """Programming time [s] to shift Vth by +target_dvt at gate bias vg."""
        vt_start = self.vt_init if vt0 is None else float(vt0)
        t_grid = np.concatenate([[0.0], np.geomspace(1e-9, float(t_max), 200)])
        tr = self.transient(vg, t_max, mode="write", vt0=vt_start, t_eval=t_grid)
        dvt = tr.vt - vt_start
        if dvt[-1] < target_dvt:
            return float("inf")
        idx = int(np.argmax(dvt >= target_dvt))
        if idx == 0:
            return float(t_grid[0])
        t0, t1 = max(t_grid[idx - 1], 1e-12), t_grid[idx]
        d0, d1 = dvt[idx - 1], dvt[idx]
        u = (target_dvt - d0) / (d1 - d0) if d1 != d0 else 0.0
        return float(math.exp(math.log(t0) + u * (math.log(t1) - math.log(t0))))


@dataclass
class MemoryTransient:
    t: np.ndarray
    vt: np.ndarray
    q_fg: np.ndarray
    v_tunnel: np.ndarray
    mode: str = "write"

    @property
    def delta_vt(self) -> np.ndarray:
        return self.vt - self.vt[0]


def _coeffs(cell: FloatingGateCell, A_coef, B_coef):
    if A_coef is None or B_coef is None:
        if cell.fn_coeffs is not None:
            return cell.fn_coeffs
        return fn_constants(cell.fn.barrier_eV, cell.fn.m_ox)
    return A_coef, B_coef


def kolodny_write_analytic(t, vg, cell: FloatingGateCell, vt0: float | None = None,
                           A_coef: float | None = None, B_coef: float | None = None):
    """Kolodny et al. 1986 Eq. (11): closed-form WRITE threshold versus time.

    Vtw(t) = Vti + Vg - (1/Kw) B / ln(A B t + E1),
    A = A_tun alpha / (X_tun C_total), B = beta X_tun,
    E1 = exp[B / (Kw (Vg + Vti - Vt(0)))].
    """
    A_coef, B_coef = _coeffs(cell, A_coef, B_coef)
    vt0 = cell.vt_init if vt0 is None else vt0
    X = cell.t_tun_cm
    A = cell.a_tun_cm2 * A_coef / (X * X * cell.c_total)  # 1/X_tun correction (see docs)
    B = B_coef * X
    Kw = cell.k_w
    E1 = math.exp(B / (Kw * (vg + cell.vti - vt0)))
    t = np.asarray(t, dtype=float)
    return cell.vti + vg - (1.0 / Kw) * B / np.log(A * B * t + E1)


def kolodny_erase_analytic(t, vd, cell: FloatingGateCell, vt0: float,
                           A_coef: float | None = None, B_coef: float | None = None):
    """Kolodny et al. 1986 Eq. (12): closed-form ERASE threshold versus time.

    Vte(t) = Vti - Vd Ke/Kw + (1/Kw) B / ln(A B t + E2),
    E2 = exp[B / (Vd Ke + Kw Vt(0) + Kw Vti)].
    A uses the same 1/X_tun correction as the WRITE solution.
    """
    A_coef, B_coef = _coeffs(cell, A_coef, B_coef)
    X = cell.t_tun_cm
    A = cell.a_tun_cm2 * A_coef / (X * X * cell.c_total)  # 1/X_tun correction (see docs)
    B = B_coef * X
    Kw, Ke = cell.k_w, cell.k_e
    E2 = math.exp(B / (vd * Ke + Kw * vt0 + Kw * cell.vti))
    t = np.asarray(t, dtype=float)
    return cell.vti - vd * Ke / Kw + (1.0 / Kw) * B / np.log(A * B * t + E2)


@dataclass
class RetentionModel:
    """UNVALIDATED against literature. Thermally activated charge loss: tau(T) = tau0 exp(Ea / kT)."""

    ea_eV: float = 1.1
    tau0_s: float = 1.0e-3
    citation: str = ""

    def tau(self, T: float) -> float:
        return self.tau0_s * math.exp(self.ea_eV / (K_B_EV * T))

    def remaining(self, t, T: float):
        return np.exp(-np.asarray(t, dtype=float) / self.tau(T))


def retention_curve(delta_vt0: float, t, T: float, model: RetentionModel):
    return delta_vt0 * model.remaining(t, T)


def fit_arrhenius(T, tau) -> tuple[float, float]:
    """Fit ln(tau) = ln(tau0) + Ea/(kT); return (Ea [eV], tau0 [s])."""
    T = np.asarray(T, dtype=float)
    y = np.log(np.asarray(tau, dtype=float))
    slope, intercept = np.polyfit(1.0 / T, y, 1)
    return float(slope * K_B_EV), float(math.exp(intercept))


def time_to_fraction(t, remaining, frac: float) -> float:
    """Time at which the remaining fraction crosses ``frac`` (log-time interpolation)."""
    t = np.asarray(t, dtype=float)
    r = np.asarray(remaining, dtype=float)
    idx = np.where(r <= frac)[0]
    if idx.size == 0:
        return float("nan")
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    x0, x1 = math.log(max(t[i - 1], 1e-300)), math.log(t[i])
    y0, y1 = r[i - 1], r[i]
    f = (y0 - frac) / (y0 - y1) if y0 != y1 else 0.0
    return float(math.exp(x0 + f * (x1 - x0)))


@dataclass
class TModelRetention:
    """Temperature-dependent charge-loss T-model (De Salvo et al.; Yu et al. 2026).

    Failure/retention time follows:
        tau_R(T) = tau0 * exp(-T / T0)
    equivalently:
        T(K) = -T0 * ln(tau_R) + T_ref,  where T_ref = T0 * ln(tau0).
    The local effective activation energy is temperature-dependent:
        E_a(T) = k_B * T^2 / T0.
    Reference: X. Yu et al., Processes 14(4), 721 (2026), DOI 10.3390/pr14040721.
    """

    t0_k: float = 17.32         # characteristic temperature T0 [K]
    t_ref_k: float = 702.96     # intercept T_ref [K] at ln(tau_R) = 0

    @property
    def tau0_s(self) -> float:
        return math.exp(self.t_ref_k / self.t0_k)

    def predict_lifetime(self, T_k: float) -> float:
        """Predicted failure time [s] at temperature T_k [K]."""
        return math.exp((self.t_ref_k - T_k) / self.t0_k)

    def effective_ea_ev(self, T_k: float) -> float:
        """Effective activation energy E_a(T) = k_B * T^2 / T0 [eV]."""
        return K_B_EV * (T_k ** 2) / self.t0_k

    @classmethod
    def fit(cls, T_k, tau_s) -> "TModelRetention":
        """Fit T(K) = -T0 * ln(tau) + T_ref from measured failure times."""
        T_arr = np.asarray(T_k, dtype=float)
        ln_tau = np.log(np.asarray(tau_s, dtype=float))
        slope, intercept = np.polyfit(ln_tau, T_arr, 1)
        return cls(t0_k=float(-slope), t_ref_k=float(intercept))


@dataclass
class DistributedTrapRetention:
    """Physical SONOS/charge-trap retention via thermionic emission from a
    distributed trap energy band plus WKB trap-to-band tunneling out through
    the tunnel oxide.

    Each trap energy level E_t in [e_min_ev, e_max_ev] decays with rate:
        lambda(E_t, T) = nu_th * exp(-(E_t - dphi_pf) / (k_B T))
                       + nu_tun * exp(-2 * kappa(E_t) * t_tun)
    Integrating over the energy distribution naturally produces logarithmic-in-time
    charge loss (Delta V_th ~ ln t) and temperature-dependent effective E_a.
    """

    e_min_ev: float = 0.90
    e_max_ev: float = 1.85
    nu_th_hz: float = 1.0e11
    nu_tun_hz: float = 1.0e13
    phi_ox_offset_ev: float = 1.05
    m_ox_eff: float = 0.42
    m_nit_eff: float = 0.50
    eps_trap: float = 7.5
    n_bins: int = 80

    def _energy_grid(self) -> np.ndarray:
        return np.linspace(self.e_min_ev, self.e_max_ev, self.n_bins)

    def rates(self, T_k: float, t_tun_cm: float, E_trap_v_cm: float = 0.0, x_nit_cm: float = 0.0) -> np.ndarray:
        E_t = self._energy_grid()
        dphi_pf = 0.0
        if E_trap_v_cm > 0.0:
            dphi_pf = math.sqrt(Q_E * E_trap_v_cm / (math.pi * EPS_0 * self.eps_trap))
        e_eff = np.maximum(E_t - dphi_pf, 0.05)
        lam_th = self.nu_th_hz * np.exp(-e_eff / (K_B_EV * T_k))

        phi_bar_j = np.maximum(self.phi_ox_offset_ev + E_t, 0.2) * Q_E
        kappa_m = np.sqrt(2.0 * self.m_ox_eff * M0_KG * phi_bar_j) / HBAR_J_S
        t_tun_m = max(t_tun_cm, 0.0) * 1.0e-2
        exp_ox = 2.0 * kappa_m * t_tun_m
        exp_nit = 0.0
        if x_nit_cm > 0.0:
            kappa_nit = np.sqrt(2.0 * self.m_nit_eff * M0_KG * np.maximum(E_t, 0.05) * Q_E) / HBAR_J_S
            exp_nit = 2.0 * kappa_nit * (x_nit_cm * 1.0e-2)
        exponent = np.minimum(exp_ox + exp_nit, 700.0)
        lam_tun = self.nu_tun_hz * np.exp(-exponent)
        return lam_th + lam_tun

    def remaining(
        self,
        t,
        T_k: float,
        t_tun_cm: float,
        E_trap_v_cm: float = 0.0,
        x_nit_cm: float = 0.0,
    ) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        lam = self.rates(T_k, t_tun_cm, E_trap_v_cm=E_trap_v_cm, x_nit_cm=x_nit_cm)
        prod = np.minimum(np.expand_dims(t_arr, axis=-1) * lam, 700.0)
        return np.mean(np.exp(-prod), axis=-1)


# ---------------------------------------------------------------------------
# SONOS charge-trap cell
# ---------------------------------------------------------------------------
@dataclass
class SonosCell:
    """UNVALIDATED against literature. SONOS cell with a single charge sheet at the nitride centroid.

    Stack (from channel): tunnel oxide t_tun, nitride t_n, blocking oxide t_blk.
    ``n_t`` is the trapped electron sheet density [cm^-2] (negative = holes).
    Capture of injected electrons with efficiency ``capture`` up to
    ``n_trap_max``; thermal emission with an Arrhenius time constant; erase by
    hole injection through the tunnel oxide plus electron back-tunnelling,
    the latter approximated by the oxide FN transmission at the reverse field
    scaled by the trapped fraction (documented simplification).
    """

    t_tun_nm: float = 2.0
    t_n_nm: float = 6.0
    t_blk_nm: float = 5.0
    eps_n_rel: float = 7.5
    eps_ox_rel: float = 3.9
    centroid_frac: float = 0.5
    n_trap_max: float = 6.0e12
    capture: float = 1.0
    vfb: float = -1.0
    emission: RetentionModel = field(default_factory=lambda: RetentionModel(ea_eV=1.0, tau0_s=1e-5))
    fn: FNParams = field(default_factory=FNParams)
    hole_injection: bool = True
    back_tunnel: bool = True
    eps_blk_rel: float | None = None
    t_hk_nm: float = 0.0
    eps_hk_rel: float = 25.0
    distributed_retention: DistributedTrapRetention = field(default_factory=DistributedTrapRetention)

    @property
    def c_below(self) -> float:
        """Capacitance per area channel -> trap centroid [F/cm^2]."""
        d = self.t_tun_nm * 1e-7 + self.centroid_frac * self.t_n_nm * 1e-7 * self.eps_ox_rel / self.eps_n_rel
        return self.eps_ox_rel * EPS_0 / d

    @property
    def _eps_blk_rel(self) -> float:
        return self.eps_ox_rel if self.eps_blk_rel is None else self.eps_blk_rel

    @property
    def c_above(self) -> float:
        """Capacitance per area trap centroid -> gate [F/cm^2]."""
        d = ((1 - self.centroid_frac) * self.t_n_nm * 1e-7 * self.eps_ox_rel / self.eps_n_rel
             + self.t_blk_nm * 1e-7 * self.eps_ox_rel / self._eps_blk_rel
             + self.t_hk_nm * 1e-7 * self.eps_ox_rel / self.eps_hk_rel)
        return self.eps_ox_rel * EPS_0 / d

    @property
    def eot_nm(self) -> float:
        """Equivalent SiO2 thickness of the full gate stack [nm]."""
        return (self.eps_ox_rel * EPS_0 / self.c_total) * 1e7

    @property
    def c_total(self) -> float:
        return 1.0 / (1.0 / self.c_below + 1.0 / self.c_above)

    def delta_vt(self, n_t: float) -> float:
        """Threshold shift from trapped electron sheet n_t [cm^-2]: dVt = q n_t / C_above."""
        return Q_E * n_t / self.c_above

    def tunnel_field(self, vg: float, n_t: float, psi_s: float = 0.0) -> float:
        """Field in the tunnel oxide [V/cm] (positive = gate positive)."""
        cb, ca = self.c_below, self.c_above
        v_t = (cb * psi_s + ca * (vg - self.vfb) - Q_E * n_t) / (cb + ca)
        D = cb * (v_t - psi_s)
        return D / (self.eps_ox_rel * EPS_0)

    def program_current(self, vg: float, n_t: float) -> float:
        E = self.tunnel_field(vg, n_t)
        if E <= 0:
            return 0.0
        return float(oxide_tunnel_current(np.array([E]), self.t_tun_nm * 1e-7, self.fn, "electron")[0])

    def erase_currents(self, vg: float, n_t: float) -> tuple[float, float]:
        E = self.tunnel_field(vg, n_t)
        if E >= 0:
            return 0.0, 0.0
        Jh = 0.0
        if self.hole_injection:
            Jh = float(oxide_tunnel_current(np.array([E]), self.t_tun_nm * 1e-7, self.fn, "hole")[0])
        Jb = 0.0
        if self.back_tunnel and n_t > 0:
            Jfull = float(oxide_tunnel_current(np.array([E]), self.t_tun_nm * 1e-7, self.fn, "electron")[0])
            Jb = Jfull * min(n_t / self.n_trap_max, 1.0)
        return Jh, Jb

    def transient(self, vg, t_end: float, n0: float = 0.0, t_eval=None,
                  T: float = 300.0, thermal_emission: bool = False,
                  tunneling: bool = True) -> "SonosTransient":
        wf = vg if callable(vg) else (lambda t, v=float(vg): v)

        def rhs(t, y):
            n = y[0]
            v = wf(t)
            dn = 0.0
            Jp = self.program_current(v, n) if tunneling else 0.0
            if Jp > 0:
                if n < 0:
                    dn += self.capture * Jp / Q_E
                else:
                    free = max(1.0 - n / self.n_trap_max, 0.0)
                    dn += self.capture * Jp / Q_E * free
            Jh, Jb = self.erase_currents(v, n) if tunneling else (0.0, 0.0)
            # hole trapping is limited by the available trap density (n >= -n_trap_max)
            free_h = min(max(1.0 + n / self.n_trap_max, 0.0), 1.0) if n < 0 else 1.0
            dn -= Jh / Q_E * free_h
            dn -= Jb / Q_E
            if thermal_emission and n > 0:
                dn -= n / self.emission.tau(T)
            return [dn]

        if t_eval is None:
            t_eval = np.concatenate([[0.0], np.geomspace(max(t_end * 1e-9, 1e-15), t_end, 200)])
        sol = solve_ivp(rhs, (0.0, float(t_end)), [float(n0)], t_eval=np.asarray(t_eval, float),
                        method="BDF", rtol=1e-7, atol=1e2)
        if not sol.success:
            raise RuntimeError(f"SONOS transient failed: {sol.message}")
        n = sol.y[0]
        return SonosTransient(t=sol.t, n_t=n, vt_shift=Q_E * n / self.c_above)

    def retention(self, n0: float, t, T: float):
        """Thermal-emission retention of trapped electrons: n(t) = n0 exp(-t/tau(T))."""
        return n0 * self.emission.remaining(t, T)

    def n_t_from_delta_vt(self, dvt: float) -> float:
        return dvt * self.c_above / Q_E

    def program_speed_vs_vpgm(
        self,
        vpgm_list,
        t_end: float = 1e-1,
        n0: float = 0.0,
        t_eval=None,
    ) -> dict[float, "SonosTransient"]:
        """Run programming transients across multiple gate voltages V_pgm."""
        return {float(v): self.transient(float(v), t_end, n0=n0, t_eval=t_eval)
                for v in vpgm_list}

    def time_to_delta_vt(
        self,
        vg: float,
        target_dvt: float,
        t_max: float = 10.0,
        n0: float = 0.0,
    ) -> float:
        """Programming time [s] to achieve delta_vt >= target_dvt."""
        t_grid = np.concatenate([[0.0], np.geomspace(1e-9, float(t_max), 200)])
        tr = self.transient(vg, t_max, n0=n0, t_eval=t_grid)
        dvt = tr.vt_shift - self.delta_vt(n0)
        if dvt[-1] < target_dvt:
            return float("inf")
        idx = int(np.argmax(dvt >= target_dvt))
        if idx == 0:
            return float(t_grid[0])
        t0, t1 = max(t_grid[idx - 1], 1e-12), t_grid[idx]
        d0, d1 = dvt[idx - 1], dvt[idx]
        u = (target_dvt - d0) / (d1 - d0) if d1 != d0 else 0.0
        return float(math.exp(math.log(t0) + u * (math.log(t1) - math.log(t0))))

    def retention_distributed(self, delta_vt0: float, t, T_k: float) -> tuple[np.ndarray, np.ndarray]:
        """Physical distributed-trap thermal emission + WKB tunnel-out retention.

        Returns (remaining_fraction, delta_vt_V) at times t [s] and temperature T_k [K].
        """
        n0 = self.n_t_from_delta_vt(abs(delta_vt0))
        e_self = abs(self.tunnel_field(0.0, n0)) * (self.eps_ox_rel / self.eps_n_rel)
        x_nit_cm = self.centroid_frac * self.t_n_nm * 1e-7
        rem = self.distributed_retention.remaining(t, T_k, self.t_tun_nm * 1e-7, E_trap_v_cm=e_self, x_nit_cm=x_nit_cm)
        return rem, delta_vt0 * rem


@dataclass
class SonosTransient:
    t: np.ndarray
    n_t: np.ndarray
    vt_shift: np.ndarray



# ---------------------------------------------------------------------------
# Ferroelectric FET (HfO2 Preisach Compact Model)
# ---------------------------------------------------------------------------
@dataclass
class FeFETCell:
    """HfO2 Ferroelectric FET compact model using a tanh-Preisach hysteresis loop
    coupled in series with an interfacial oxide (IL) and MOSFET channel.

    Reference: Z. Li, W. Han, Z. Liu, Electronics 15(6), 1274 (2026),
    DOI 10.3390/electronics15061274 (open access).
    """

    t_fe_nm: float = 10.0       # ferroelectric HfO2 thickness [nm]
    eps_fe: float = 30.0        # linear dielectric permittivity of HfO2
    p_s_uC_cm2: float = 25.0    # saturation polarization [uC/cm^2]
    p_r_uC_cm2: float = 18.0    # remnant polarization [uC/cm^2]
    e_c_mv_cm: float = 1.0      # coercive field [MV/cm]
    t_il_nm: float = 1.0        # interfacial SiO2 thickness [nm]
    eps_il: float = 3.9         # interfacial SiO2 permittivity
    vth0: float = 0.50          # baseline MOSFET threshold voltage [V]

    @property
    def _delta_e(self) -> float:
        ratio = min(max(self.p_r_uC_cm2 / self.p_s_uC_cm2, 1e-3), 0.999)
        return (self.e_c_mv_cm * 1e6) / math.atanh(ratio)

    def polarization(self, e_fe_v_cm, branch: str = "up") -> np.ndarray:
        """Major-loop Preisach polarization P(E_FE) [C/cm^2]."""
        e = np.asarray(e_fe_v_cm, dtype=float)
        ec = self.e_c_mv_cm * 1e6
        shift = ec if branch == "up" else -ec
        return (self.p_s_uC_cm2 * 1e-6) * np.tanh((e - shift) / self._delta_e)

    def q_fe(self, v_fe, branch: str = "up") -> np.ndarray:
        """Total ferroelectric charge Q_FE = eps0*eps_fe*E_FE + P(E_FE) [C/cm^2]."""
        v = np.asarray(v_fe, dtype=float)
        e = v / (self.t_fe_nm * 1e-7)
        return EPS_0 * self.eps_fe * e + self.polarization(e, branch=branch)

    def hysteresis_loop(self, v_fe_max: float = 3.0, n_pts: int = 201) -> dict[str, np.ndarray]:
        """Return MFM capacitor Q_FE vs V_FE major hysteresis loop [uC/cm^2]."""
        v_up = np.linspace(-v_fe_max, v_fe_max, n_pts)
        v_dn = np.linspace(v_fe_max, -v_fe_max, n_pts)
        return {
            "v_up": v_up,
            "q_up_uC_cm2": self.q_fe(v_up, "up") * 1e6,
            "v_dn": v_dn,
            "q_dn_uC_cm2": self.q_fe(v_dn, "down") * 1e6,
        }

    def memory_window_analytic(self) -> float:
        """Ideal ferroelectric memory window MW = 2 * E_c * t_FE [V]."""
        return 2.0 * (self.e_c_mv_cm * 1e6) * (self.t_fe_nm * 1e-7)

    def _solve_v_fe_at_threshold(self, q_th: float, branch: str) -> float:
        v_lim = max(10.0 * (self.e_c_mv_cm * 1e6) * (self.t_fe_nm * 1e-7), 10.0)
        return float(brentq(lambda v: float(self.q_fe(v, branch)) - q_th, -v_lim, v_lim))

    def memory_window(self, q_th_c_cm2: float = 0.0) -> dict[str, float]:
        """Compute Vth_L (down branch), Vth_H (up branch), and MW = Vth_H - Vth_L."""
        c_il = EPS_0 * self.eps_il / (self.t_il_nm * 1e-7)
        v_fe_h = self._solve_v_fe_at_threshold(q_th_c_cm2, "up")
        v_fe_l = self._solve_v_fe_at_threshold(q_th_c_cm2, "down")
        v_il = q_th_c_cm2 / c_il
        vth_h = self.vth0 + v_fe_h + v_il
        vth_l = self.vth0 + v_fe_l + v_il
        return {
            "vth_low_v": float(vth_l),
            "vth_high_v": float(vth_h),
            "mw_v": float(vth_h - vth_l),
            "mw_ideal_v": float(self.memory_window_analytic()),
        }


# ---------------------------------------------------------------------------
# Ready-to-use Memory Cell Presets
# ---------------------------------------------------------------------------
def preset_fg_nand_cell(t_tun_nm: float = 8.5, coupling_ratio: float = 0.65) -> FloatingGateCell:
    """Planar floating-gate NAND cell preset (channel FN program/erase)."""
    c_tot = 1.0e-15
    c_pp = coupling_ratio * c_tot
    c_tun = 0.25 * (1.0 - coupling_ratio) * c_tot
    c_gox = c_tot - c_pp - c_tun
    return FloatingGateCell(
        c_pp=c_pp,
        c_tun=c_tun,
        c_gox=c_gox,
        t_tun_cm=t_tun_nm * 1e-7,
        a_tun_cm2=4.0e-11,
        vti=0.5,
        vt_init=-1.0,
        direct_tunneling=True,
        tunnel_terminal="channel",
    )


def preset_fg_nor_cell(t_tun_nm: float = 9.0, coupling_ratio: float = 0.65) -> FloatingGateCell:
    """Floating-gate NOR cell preset (CHE program, FN drain erase)."""
    c_tot = 2.0e-15
    c_pp = coupling_ratio * c_tot
    c_tun = 0.15 * c_tot
    c_gox = c_tot - c_pp - c_tun
    return FloatingGateCell(
        c_pp=c_pp,
        c_tun=c_tun,
        c_gox=c_gox,
        t_tun_cm=t_tun_nm * 1e-7,
        a_tun_cm2=1.0e-10,
        vti=0.6,
        vt_init=0.6,
        direct_tunneling=True,
        tunnel_terminal="drain",
    )


def preset_sonos_cell(
    t_tun_nm: float = 3.5,
    t_nit_nm: float = 6.0,
    t_blk_nm: float = 7.0,
) -> SonosCell:
    """Standard SiO2/Si3N4/SiO2 (SONOS) charge-trap cell preset."""
    return SonosCell(
        t_tun_nm=t_tun_nm,
        t_n_nm=t_nit_nm,
        t_blk_nm=t_blk_nm,
        eps_ox_rel=3.9,
        eps_n_rel=7.5,
        eps_blk_rel=3.9,
        n_trap_max=4.0e13,
        capture=0.5,
        vfb=-0.5,
    )


def preset_tanos_cell(
    t_tun_nm: float = 4.0,
    t_nit_nm: float = 7.0,
    t_blk_nm: float = 10.0,
) -> SonosCell:
    """TANOS (TaN / Al2O3 / Si3N4 / SiO2 / Si) charge-trap cell preset."""
    return SonosCell(
        t_tun_nm=t_tun_nm,
        t_n_nm=t_nit_nm,
        t_blk_nm=t_blk_nm,
        eps_ox_rel=3.9,
        eps_n_rel=7.5,
        eps_blk_rel=9.0,
        n_trap_max=4.5e13,
        capture=0.5,
        vfb=0.0,
    )


def preset_fefet_cell(t_fe_nm: float = 10.0, e_c_mv_cm: float = 1.0) -> FeFETCell:
    """HfO2 FeFET cell preset (Preisach model, Li et al. Electronics 2026)."""
    return FeFETCell(
        t_fe_nm=t_fe_nm,
        eps_fe=30.0,
        p_s_uC_cm2=25.0,
        p_r_uC_cm2=18.0,
        e_c_mv_cm=e_c_mv_cm,
        t_il_nm=1.0,
        eps_il=3.9,
        vth0=0.50,
    )


# ---------------------------------------------------------------------------
# Readout with the 2D MOSFET solver
# ---------------------------------------------------------------------------
def mosfet_readout(
    sigma_list_cm2,
    t_ox_nm: float = 8.0,
    L_gate_um: float = 1.0,
    Na_sub: float = 1.0e17,
    workfunction_shift: float = -0.56,
    vg=None,
    vd: float = 0.05,
) -> list[dict]:
    """Read Vth of a planar n-MOSFET with stored sheet charge at the Si/SiO2 interface.

    ``sigma_list_cm2`` are signed sheet densities [cm^-2] (+ = positive charge).
    The stored memory charge is mapped to an equivalent interface sheet charge
    that produces the same control-gate threshold shift (documented mapping).
    """
    from simtcad.geom.mesh2d import build_mosfet_2d, SheetCharge
    from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
    from simtcad.device.analytic import extract_mosfet_metrics

    if vg is None:
        vg = np.linspace(-1.5, 4.5, 61)
    out = []
    L_sd = 0.5e-4
    L_g = L_gate_um * 1e-4
    for sigma in sigma_list_cm2:
        m = build_mosfet_2d(L_gate_um=L_gate_um, t_ox_nm=t_ox_nm, Na_sub=Na_sub,
                            workfunction_shift=workfunction_shift, nx_sd=8, nx_ch=16,
                            ny_si_surf=10, ny_si_bulk=6)
        H = 0.8e-4
        X, Y = np.meshgrid(m.x, m.y)
        mask = (np.abs(Y - H) < 1e-12) & (X >= L_sd - 1e-12) & (X <= L_sd + L_g + 1e-12)
        iys, ixs = np.where(mask)
        idx = (iys * m.x.size + ixs).astype(np.int64)
        dx = np.diff(m.x)
        Ln = np.zeros(m.x.size)
        Ln[:-1] += dx / 2
        Ln[1:] += dx / 2
        if sigma != 0.0:
            m.sheet_charges.append(SheetCharge("memory_stored", float(sigma), idx, Ln[ixs]))
        s = DeviceSolver2D(m, config=SolverConfig(engine="python"))
        res = s.sweep_bias("gate", vg, fixed_biases={"drain": vd})
        Id = np.array([abs(r.currents["drain"]) for r in res])
        met = extract_mosfet_metrics(vg, Id, vd, L_cm=L_g)
        out.append({
            "sigma_cm2": float(sigma),
            "vth_const_current": float(met.vth_const_curr),
            "vth_extrapolated": float(met.vth_extrap),
            "ss_mv_dec": float(met.ss_mv_dec),
            "converged": bool(all(r.converged for r in res)),
            "vg": np.asarray(vg),
            "id": Id,
        })
    return out
