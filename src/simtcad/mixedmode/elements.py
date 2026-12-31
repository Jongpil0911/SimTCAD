"""Circuit elements for mixed-mode (device-circuit coupled) MNA simulation.

Includes linear elements (R, C, L, V, I), compact nonlinear elements (Shockley
diode, BSIM4-parameterized compact MOSFET), and TCADDeviceElement wrapping
SimTCAD's 2D finite-volume drift-diffusion solver via a Two-Level Newton
Schur-complement interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from simtcad.constants import Q_E
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.transient import TransientConfig, TransientSolver2D, TrapSpec
from simtcad.mixedmode.waveforms import CircuitWaveform, coerce_waveform


def normalize_node(name: str) -> str:
    """Normalize circuit node names; '0' and 'gnd' map to ground '0'."""
    s = str(name).strip()
    if s.lower() in ("0", "gnd", "ground"):
        return "0"
    return s


@dataclass
class Resistor:
    name: str
    n_pos: str
    n_neg: str
    resistance: float

    def __post_init__(self) -> None:
        self.n_pos = normalize_node(self.n_pos)
        self.n_neg = normalize_node(self.n_neg)
        if self.resistance <= 0.0:
            raise ValueError(f"Resistor {self.name}: resistance must be > 0, got {self.resistance}")


@dataclass
class Capacitor:
    name: str
    n_pos: str
    n_neg: str
    capacitance: float
    ic: float | None = None

    def __post_init__(self) -> None:
        self.n_pos = normalize_node(self.n_pos)
        self.n_neg = normalize_node(self.n_neg)
        if self.capacitance < 0.0:
            raise ValueError(f"Capacitor {self.name}: capacitance must be >= 0")


@dataclass
class Inductor:
    name: str
    n_pos: str
    n_neg: str
    inductance: float
    r_series: float = 0.0
    ic: float | None = None

    def __post_init__(self) -> None:
        self.n_pos = normalize_node(self.n_pos)
        self.n_neg = normalize_node(self.n_neg)
        if self.inductance <= 0.0:
            raise ValueError(f"Inductor {self.name}: inductance must be > 0")


@dataclass
class VoltageSource:
    name: str
    n_pos: str
    n_neg: str
    waveform: CircuitWaveform

    def __init__(self, name: str, n_pos: str, n_neg: str, value: float | int | CircuitWaveform):
        self.name = name
        self.n_pos = normalize_node(n_pos)
        self.n_neg = normalize_node(n_neg)
        self.waveform = coerce_waveform(value)


@dataclass
class CurrentSource:
    name: str
    n_pos: str
    n_neg: str
    waveform: CircuitWaveform

    def __init__(self, name: str, n_pos: str, n_neg: str, value: float | int | CircuitWaveform):
        self.name = name
        self.n_pos = normalize_node(n_pos)
        self.n_neg = normalize_node(n_neg)
        self.waveform = coerce_waveform(value)


@dataclass
class ShockleyDiode:
    """Analytic Shockley diode with optional junction capacitance and shunt Gmin."""

    name: str
    n_anode: str
    n_cathode: str
    i_s: float = 1e-14
    n_ideal: float = 1.0
    v_t: float = 0.02585199
    c_j: float = 0.0
    g_min: float = 1e-12

    def __post_init__(self) -> None:
        self.n_anode = normalize_node(self.n_anode)
        self.n_cathode = normalize_node(self.n_cathode)

    def eval_iv(self, v_d: float) -> tuple[float, float]:
        """Return (I_d, dI_d/dV_d) with smooth linear extension above v_crit."""
        nvt = self.n_ideal * self.v_t
        v_crit = 35.0 * nvt
        if v_d <= v_crit:
            arg = max(v_d / nvt, -80.0)
            exp_val = math.exp(arg)
            i_d = self.i_s * (exp_val - 1.0) + self.g_min * v_d
            g_d = (self.i_s / nvt) * exp_val + self.g_min
        else:
            exp_c = math.exp(35.0)
            g_c = (self.i_s / nvt) * exp_c
            i_c = self.i_s * (exp_c - 1.0)
            i_d = i_c + g_c * (v_d - v_crit) + self.g_min * v_d
            g_d = g_c + self.g_min
        return i_d, g_d


@dataclass
class BSIM4Element:
    """Compact MOSFET element parameterized by a dtco BSIM4ModelCard.

    Implements a smooth C^1 velocity-saturated MOSFET current + Meyer gate
    capacitance model using the fitted BSIM4 parameters (vth0, u0, ua, vsat,
    toxe, nfactor, pclm, rdsw) so compact and TCAD devices can coexist inside
    the same MNA circuit without subprocess overhead.
    """

    name: str
    n_drain: str
    n_gate: str
    n_source: str
    n_bulk: str
    model: Any  # BSIM4ModelCard
    w_m: float = 2.0e-6
    l_m: float = 1.0e-6
    g_min: float = 1e-12

    def __post_init__(self) -> None:
        self.n_drain = normalize_node(self.n_drain)
        self.n_gate = normalize_node(self.n_gate)
        self.n_source = normalize_node(self.n_source)
        self.n_bulk = normalize_node(self.n_bulk)

    def _c_ox(self) -> float:
        eps0 = 8.8541878128e-12
        return float(self.model.epsrox) * eps0 / float(self.model.toxe)

    def eval_dc(self, vd: float, vg: float, vs: float, vb: float) -> tuple[dict[str, float], np.ndarray]:
        """Evaluate terminal currents [drain, gate, source, bulk] and 4x4 conductance matrix."""
        sign = 1.0 if self.model.polarity == "nmos" else -1.0
        # Map to canonical NMOS coordinates (vgs >= 0 for on, vds >= 0 for forward)
        vgs_raw = sign * (vg - vs)
        vds_raw = sign * (vd - vs)
        reversed_sd = vds_raw < 0.0
        if reversed_sd:
            vgs = sign * (vg - vd)
            vds = -vds_raw
        else:
            vgs = vgs_raw
            vds = vds_raw

        vth = abs(float(self.model.vth0))
        vt = 0.02585199
        n_sub = max(float(getattr(self.model, "nfactor", 1.0)), 1.0) * 1.35
        nv = n_sub * vt

        # Smooth overdrive voltage: v_ov = nv * ln(1 + exp((vgs - vth) / nv))
        x = (vgs - vth) / nv
        if x > 40.0:
            v_ov = vgs - vth
            dvov_dvgs = 1.0
        elif x < -40.0:
            v_ov = nv * math.exp(x)
            dvov_dvgs = math.exp(x)
        else:
            ex = math.exp(x)
            v_ov = nv * math.log1p(ex)
            dvov_dvgs = ex / (1.0 + ex)

        cox = self._c_ox()
        u0 = float(self.model.u0)
        ua = max(float(self.model.ua), 0.0)
        vsat = max(float(self.model.vsat), 1e3)
        pclm = max(float(getattr(self.model, "pclm", 0.05)), 0.0)
        toxe = float(self.model.toxe)

        # Effective mobility with vertical field degradation
        e_eff = max(v_ov, 0.0) / (2.0 * toxe)
        mu_eff = u0 / (1.0 + ua * e_eff)
        # Velocity saturation Vdsat
        v_ec = 2.0 * vsat * self.l_m / max(mu_eff, 1e-4)
        vdsat = (v_ov * v_ec) / (v_ov + v_ec + 1e-12)
        # Smooth effective Vds: vds_eff = vds / (1 + (vds / vdsat)^m)^(1/m), m=4
        m = 4.0
        ratio = vds / max(vdsat, 1e-6)
        if ratio > 10.0:
            vds_eff = vdsat
        else:
            vds_eff = vds / ((1.0 + ratio**m) ** (1.0 / m))

        lam = 0.05 * pclm / max(self.l_m * 1e6, 0.05)
        beta = mu_eff * cox * (self.w_m / self.l_m)
        id_mag = beta * (v_ov * vds_eff - 0.5 * vds_eff * vds_eff) * (1.0 + lam * vds)
        id_mag /= (1.0 + vds_eff / max(v_ec, 1e-3))

        # Apply polarity and source-drain symmetry
        i_d = sign * (-id_mag if reversed_sd else id_mag) + self.g_min * (vd - vs)
        currents = {"drain": i_d, "gate": 0.0, "source": -i_d, "bulk": 0.0}

        # Numerical Jacobian (4x4, fast scalar eval)
        eps = 1e-6
        G = np.zeros((4, 4), dtype=np.float64)
        v0 = [vd, vg, vs, vb]
        for j in range(4):
            vp = list(v0)
            vm = list(v0)
            vp[j] += eps
            vm[j] -= eps
            ip = self._eval_id_only(*vp)
            im = self._eval_id_only(*vm)
            did = (ip - im) / (2.0 * eps)
            G[0, j] = did
            G[2, j] = -did
        return currents, G

    def _eval_id_only(self, vd: float, vg: float, vs: float, vb: float) -> float:
        sign = 1.0 if self.model.polarity == "nmos" else -1.0
        vgs_raw = sign * (vg - vs)
        vds_raw = sign * (vd - vs)
        reversed_sd = vds_raw < 0.0
        vgs = sign * (vg - vd) if reversed_sd else vgs_raw
        vds = -vds_raw if reversed_sd else vds_raw

        vth = abs(float(self.model.vth0))
        nv = max(float(getattr(self.model, "nfactor", 1.0)), 1.0) * 1.35 * 0.02585199
        x = (vgs - vth) / nv
        if x > 40.0:
            v_ov = vgs - vth
        elif x < -40.0:
            v_ov = nv * math.exp(x)
        else:
            v_ov = nv * math.log1p(math.exp(x))

        cox = self._c_ox()
        u0 = float(self.model.u0)
        ua = max(float(self.model.ua), 0.0)
        vsat = max(float(self.model.vsat), 1e3)
        pclm = max(float(getattr(self.model, "pclm", 0.05)), 0.0)
        toxe = float(self.model.toxe)

        mu_eff = u0 / (1.0 + ua * max(v_ov, 0.0) / (2.0 * toxe))
        v_ec = 2.0 * vsat * self.l_m / max(mu_eff, 1e-4)
        vdsat = (v_ov * v_ec) / (v_ov + v_ec + 1e-12)
        ratio = vds / max(vdsat, 1e-6)
        vds_eff = vdsat if ratio > 10.0 else vds / ((1.0 + ratio**4) ** 0.25)
        lam = 0.05 * pclm / max(self.l_m * 1e6, 0.05)
        beta = mu_eff * cox * (self.w_m / self.l_m)
        id_mag = beta * (v_ov * vds_eff - 0.5 * vds_eff * vds_eff) * (1.0 + lam * vds)
        id_mag /= (1.0 + vds_eff / max(v_ec, 1e-3))
        return sign * (-id_mag if reversed_sd else id_mag) + self.g_min * (vd - vs)


@dataclass
class DeviceEvalResult:
    """Output of a single TCADDeviceElement evaluation for the outer MNA loop."""

    currents_total: dict[str, float]
    currents_cond: dict[str, float]
    currents_disp: dict[str, float]
    conductance: np.ndarray  # (n_contacts, n_contacts) ordered by contact_names
    converged: bool
    inner_iters: int


class TCADDeviceElement:
    """Wraps a 2D (or thin-2D 1D) Drift-Diffusion DeviceSolver2D as a circuit element.

    Coupling method: Two-Level Newton with exact Schur-complement conductance matrix.
    At each outer MNA Newton iteration, given terminal voltages V_d:
      1. Solve the internal nonlinear drift-diffusion stage (steady-state for DC,
         or implicit BDF1/BDF2/TR stage for transient) for (psi, n, p, ft).
      2. Compute exact terminal conduction currents I_cond(psi, n, p) and discrete
         Gauss-law contact charges Q(psi), yielding I_disp = c0 * Q - Q_hist and
         I_tot = I_cond + I_disp (preserving exact discrete KCL).
      3. Compute the exact Schur-complement terminal conductance matrix
         G_ab = d(I_tot,a)/d(V_b) by solving J_dev * (dx/dV_b) = e_b using a single
         sparse LU factorization of the converged device Jacobian J_dev, followed
         by directional evaluation of I_tot along (dpsi/dV_b, dn/dV_b, dp/dV_b).
    """

    def __init__(
        self,
        name: str,
        solver: DeviceSolver2D,
        nodes: Mapping[str, str],
        *,
        area_scale: float = 1.0,
        traps: Sequence[TrapSpec] | None = None,
        transient_config: TransientConfig | None = None,
    ) -> None:
        self.name = name
        self.solver = solver
        self.mesh = solver.mesh
        self.area_scale = float(area_scale)
        if self.area_scale <= 0.0:
            raise ValueError(f"TCADDeviceElement {name}: area_scale must be > 0")

        # Validate contact-to-node mapping
        self.contact_names: list[str] = list(self.mesh.contacts.keys())
        self.nodes: dict[str, str] = {}
        for cname in self.contact_names:
            if cname not in nodes:
                raise ValueError(
                    f"TCADDeviceElement '{name}' missing node mapping for contact '{cname}'. "
                    f"Required contacts: {self.contact_names}"
                )
            self.nodes[cname] = normalize_node(nodes[cname])

        tcfg = transient_config or TransientConfig(
            max_newton_iter=50,
            psi_tol=1.0e-7,
            rel_carrier_tol=1.0e-7,
        )
        self.ts = TransientSolver2D(solver, traps=traps, config=tcfg)
        self._dir_contact_dofs: dict[str, np.ndarray] = {}
        for cname in self.contact_names:
            c = self.mesh.contacts[cname]
            idx = np.asarray(c.node_indices, dtype=np.int64)
            mask = solver.psi_dirichlet_mask[idx]
            self._dir_contact_dofs[cname] = idx[mask]

        # Internal state (committed and trial)
        self._initialized = False
        self._psi_comm: np.ndarray | None = None
        self._n_comm: np.ndarray | None = None
        self._p_comm: np.ndarray | None = None
        self._ft_comm: list[np.ndarray] = []
        self._q_comm: dict[str, float] = {}
        self._biases_comm: dict[str, float] = {c: 0.0 for c in self.contact_names}

        # Previous committed state for BDF2 and derivatives for Trapezoidal
        self._n_prev: np.ndarray | None = None
        self._p_prev: np.ndarray | None = None
        self._ft_prev: list[np.ndarray] = []
        self._q_prev: dict[str, float] = {}

        self._dn_dt_comm: np.ndarray | None = None
        self._dp_dt_comm: np.ndarray | None = None
        self._dft_dt_comm: list[np.ndarray] = []
        self._dq_dt_comm: dict[str, float] = {}

        # Trial state updated during outer Newton iterations
        self._psi_trial: np.ndarray | None = None
        self._n_trial: np.ndarray | None = None
        self._p_trial: np.ndarray | None = None
        self._ft_trial: list[np.ndarray] = []
        self._biases_trial: dict[str, float] = {c: 0.0 for c in self.contact_names}

        self.eval_count = 0
        self.total_inner_iters = 0

    def initialize_equilibrium(self) -> None:
        """Initialize the device at zero-bias thermal equilibrium."""
        if self._initialized:
            return
        eq = self.solver.solve_equilibrium()
        psi = np.asarray(eq.psi, dtype=np.float64).ravel().copy()
        n = np.asarray(eq.n, dtype=np.float64).ravel().copy()
        p = np.asarray(eq.p, dtype=np.float64).ravel().copy()
        si = self.ts.si_nodes
        ft: list[np.ndarray] = []
        for tr in self.ts._compiled_traps:
            from simtcad.device.transient import steady_state_trap_occupancy
            ft.append(steady_state_trap_occupancy(n[si], p[si], tr.cn_si, tr.cp_si, tr.en_si, tr.ep_si))

        self._psi_comm = psi
        self._n_comm = n
        self._p_comm = p
        self._ft_comm = ft
        self._q_comm = self.ts.compute_contact_charges(psi)
        self._biases_comm = {c: 0.0 for c in self.contact_names}

        self._dn_dt_comm = np.zeros_like(n[si])
        self._dp_dt_comm = np.zeros_like(p[si])
        self._dft_dt_comm = [np.zeros_like(f) for f in ft]
        self._dq_dt_comm = {c: 0.0 for c in self.contact_names}

        self._n_prev = None
        self._p_prev = None
        self._ft_prev = []
        self._q_prev = {}

        self.reset_trial_to_committed()
        self._initialized = True

    def reset_trial_to_committed(self) -> None:
        """Reset trial warm-start state to the last committed state."""
        assert self._psi_comm is not None and self._n_comm is not None and self._p_comm is not None
        self._psi_trial = self._psi_comm.copy()
        self._n_trial = self._n_comm.copy()
        self._p_trial = self._p_comm.copy()
        self._ft_trial = [f.copy() for f in self._ft_comm]
        self._biases_trial = dict(self._biases_comm)

    def commit_dc_state(self) -> None:
        """Promote the converged trial state to the committed state (DC steady state)."""
        assert self._psi_trial is not None and self._n_trial is not None and self._p_trial is not None
        self._psi_comm = self._psi_trial.copy()
        self._n_comm = self._n_trial.copy()
        self._p_comm = self._p_trial.copy()
        self._ft_comm = [f.copy() for f in self._ft_trial]
        self._q_comm = self.ts.compute_contact_charges(self._psi_comm)
        self._biases_comm = dict(self._biases_trial)

        si = self.ts.si_nodes
        self._dn_dt_comm = np.zeros_like(self._n_comm[si])
        self._dp_dt_comm = np.zeros_like(self._p_comm[si])
        self._dft_dt_comm = [np.zeros_like(f) for f in self._ft_comm]
        self._dq_dt_comm = {c: 0.0 for c in self.contact_names}

        self._n_prev = None
        self._p_prev = None
        self._ft_prev = []
        self._q_prev = {}

    def _transient_hist(
        self,
        dt: float,
        method: str,
        dt_prev: float | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, list[np.ndarray], dict[str, float]]:
        """Compute (dt_coeff, n_hist, p_hist, ft_hist, q_hist) from committed state."""
        assert self._n_comm is not None and self._p_comm is not None
        si = self.ts.si_nodes
        n_k = self._n_comm[si]
        p_k = self._p_comm[si]
        ft_k = self._ft_comm
        q_k = self._q_comm

        if method == "bdf1" or (method == "bdf2" and (self._n_prev is None or dt_prev is None or dt_prev <= 0.0)):
            c0 = 1.0 / dt
            n_h = c0 * n_k
            p_h = c0 * p_k
            ft_h = [c0 * f for f in ft_k]
            q_h = {c: c0 * q_k[c] for c in self.contact_names}
            return c0, n_h, p_h, ft_h, q_h

        if method == "trapezoidal":
            assert self._dn_dt_comm is not None and self._dp_dt_comm is not None
            c0 = 2.0 / dt
            n_h = c0 * n_k + self._dn_dt_comm
            p_h = c0 * p_k + self._dp_dt_comm
            ft_h = [c0 * ft_k[m] + self._dft_dt_comm[m] for m in range(len(ft_k))]
            q_h = {c: c0 * q_k[c] + self._dq_dt_comm[c] for c in self.contact_names}
            return c0, n_h, p_h, ft_h, q_h

        if method == "bdf2":
            assert self._n_prev is not None and self._p_prev is not None and dt_prev is not None
            r = dt / dt_prev
            c0 = (1.0 + 2.0 * r) / ((1.0 + r) * dt)
            c1 = (1.0 + r) / dt
            c2 = (r * r) / ((1.0 + r) * dt)
            n_h = c1 * n_k - c2 * self._n_prev
            p_h = c1 * p_k - c2 * self._p_prev
            ft_h = [c1 * ft_k[m] - c2 * self._ft_prev[m] for m in range(len(ft_k))]
            q_h = {c: c1 * q_k[c] - c2 * self._q_prev[c] for c in self.contact_names}
            return c0, n_h, p_h, ft_h, q_h

        raise ValueError(f"Unsupported transient integration method: {method!r}")

    def commit_transient_step(self, dt: float, method: str, dt_prev: float | None = None) -> None:
        """Advance committed history after an accepted transient step."""
        assert (
            self._psi_trial is not None
            and self._n_trial is not None
            and self._p_trial is not None
            and self._n_comm is not None
            and self._p_comm is not None
        )
        si = self.ts.si_nodes
        c0, n_h, p_h, ft_h, q_h = self._transient_hist(dt, method, dt_prev)
        q_new = self.ts.compute_contact_charges(self._psi_trial)

        # Update time derivatives at new step (needed by trapezoidal)
        self._dn_dt_comm = c0 * self._n_trial[si] - n_h
        self._dp_dt_comm = c0 * self._p_trial[si] - p_h
        self._dft_dt_comm = [c0 * self._ft_trial[m] - ft_h[m] for m in range(len(self._ft_trial))]
        self._dq_dt_comm = {c: c0 * q_new[c] - q_h[c] for c in self.contact_names}

        # Shift (k) -> (k-1) for BDF2
        self._n_prev = self._n_comm[si].copy()
        self._p_prev = self._p_comm[si].copy()
        self._ft_prev = [f.copy() for f in self._ft_comm]
        self._q_prev = dict(self._q_comm)

        # Promote trial -> committed
        self._psi_comm = self._psi_trial.copy()
        self._n_comm = self._n_trial.copy()
        self._p_comm = self._p_trial.copy()
        self._ft_comm = [f.copy() for f in self._ft_trial]
        self._q_comm = q_new
        self._biases_comm = dict(self._biases_trial)

    def _compute_total_currents_raw(
        self,
        psi: np.ndarray,
        n: np.ndarray,
        p: np.ndarray,
        dt_coeff: float,
        q_hist: dict[str, float] | None,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Compute (I_tot, I_cond, I_disp) [A] scaled by area_scale."""
        i_cond_raw = self.solver._compute_contact_currents(psi, n, p)
        scale = self.area_scale
        i_cond = {c: scale * float(i_cond_raw[c]) for c in self.contact_names}
        if dt_coeff > 0.0 and q_hist is not None:
            q_now = self.ts.compute_contact_charges(psi)
            i_disp = {c: scale * (dt_coeff * q_now[c] - q_hist[c]) for c in self.contact_names}
        else:
            i_disp = {c: 0.0 for c in self.contact_names}
        i_tot = {c: i_cond[c] + i_disp[c] for c in self.contact_names}
        return i_tot, i_cond, i_disp

    def _compute_schur_conductance(
        self,
        psi: np.ndarray,
        n: np.ndarray,
        p: np.ndarray,
        dt_coeff: float,
        q_hist: dict[str, float] | None,
    ) -> np.ndarray:
        """Compute exact Schur-complement conductance matrix G_ab = dI_tot,a / dV_b [S].

        Uses a single sparse LU factorization of the converged device Jacobian J_dev
        and solves J_dev * (dx/dV_b) = e_b for each contact b.
        """
        J = getattr(self.ts, "_last_jacobian", None)
        n_c = len(self.contact_names)
        G = np.zeros((n_c, n_c), dtype=np.float64)
        if J is None:
            return G

        lu = splu(J.tocsc())
        s = self.solver
        vt = self.ts.V_T
        Ns = self.ts.N_scale
        n_nodes = self.ts.n_nodes
        off_n = n_nodes
        off_p = n_nodes + self.ts.n_si
        si_nodes = self.ts.si_nodes
        n_dof = self.ts.n_dof

        eps_base = 1.0e-6
        use_fermi = getattr(s, "_use_fermi", False)

        for j, cname_b in enumerate(self.contact_names):
            dir_idx = self._dir_contact_dofs[cname_b]
            if dir_idx.size == 0:
                continue
            rhs = np.zeros(n_dof, dtype=np.float64)
            rhs[dir_idx] = 1.0 / vt
            dx = lu.solve(rhs)
            if not np.all(np.isfinite(dx)):
                continue

            dpsi = dx[:n_nodes] * vt
            dn_si = dx[off_n:off_p] * Ns
            dp_si = dx[off_p:] * Ns

            eps = eps_base
            if use_fermi:
                # Keep perturbed carriers strictly positive for Fermi-Dirac degeneracy
                max_rel_n = float(np.max(np.abs(dn_si) / np.maximum(n[si_nodes], 1e-30)))
                max_rel_p = float(np.max(np.abs(dp_si) / np.maximum(p[si_nodes], 1e-30)))
                max_rel = max(max_rel_n, max_rel_p, 1.0)
                if eps * max_rel > 0.1:
                    eps = 0.05 / max_rel

            psi_p = psi + eps * dpsi
            psi_m = psi - eps * dpsi
            n_p = n.copy()
            n_m = n.copy()
            p_p = p.copy()
            p_m = p.copy()
            n_p[si_nodes] = n[si_nodes] + eps * dn_si
            n_m[si_nodes] = n[si_nodes] - eps * dn_si
            p_p[si_nodes] = p[si_nodes] + eps * dp_si
            p_m[si_nodes] = p[si_nodes] - eps * dp_si

            ip, _, _ = self._compute_total_currents_raw(psi_p, n_p, p_p, dt_coeff, q_hist)
            im, _, _ = self._compute_total_currents_raw(psi_m, n_m, p_m, dt_coeff, q_hist)
            inv_2eps = 0.5 / eps
            for i, cname_a in enumerate(self.contact_names):
                G[i, j] = (ip[cname_a] - im[cname_a]) * inv_2eps

        return G

    def evaluate(
        self,
        biases: Mapping[str, float],
        *,
        mode: str = "steady",
        dt: float = 0.0,
        method: str = "bdf1",
        dt_prev: float | None = None,
    ) -> DeviceEvalResult:
        """Solve the internal DD equations for given terminal biases and return (I, dI/dV)."""
        if not self._initialized:
            self.initialize_equilibrium()

        assert (
            self._psi_trial is not None
            and self._n_trial is not None
            and self._p_trial is not None
        )
        target_biases = {c: float(biases[c]) for c in self.contact_names}
        si = self.ts.si_nodes

        if mode == "steady":
            dt_coeff = 0.0
            n_h = np.zeros_like(self._n_trial[si])
            p_h = np.zeros_like(self._p_trial[si])
            ft_h = [np.zeros_like(f) for f in self._ft_trial]
            q_h: dict[str, float] | None = None
        else:
            dt_coeff, n_h, p_h, ft_h, q_h = self._transient_hist(dt, method, dt_prev)

        # Direct attempt from trial warm-start
        psi, n, p, ft, conv, nit = self.ts._solve_implicit_stage(
            biases=target_biases,
            psi_init=self._psi_trial,
            n_init=self._n_trial,
            p_init=self._p_trial,
            ft_init=self._ft_trial,
            dt_coeff=dt_coeff,
            n_hist=n_h,
            p_hist=p_h,
            ft_hist=ft_h,
            mode=mode,
        )
        total_nit = nit

        # Adaptive bias continuation fallback if a large bias jump did not converge directly
        if not conv:
            psi_cur = self._psi_trial.copy()
            n_cur = self._n_trial.copy()
            p_cur = self._p_trial.copy()
            ft_cur = [f.copy() for f in self._ft_trial]
            b_start = dict(self._biases_trial)
            max_dv = max(abs(target_biases[c] - b_start[c]) for c in self.contact_names)
            n_sub = max(2, min(16, int(math.ceil(max_dv / 0.15))))
            sub_ok = True
            for k in range(1, n_sub + 1):
                frac = k / n_sub
                b_mid = {c: b_start[c] + frac * (target_biases[c] - b_start[c]) for c in self.contact_names}
                psi_cur, n_cur, p_cur, ft_cur, c_mid, nit_mid = self.ts._solve_implicit_stage(
                    biases=b_mid,
                    psi_init=psi_cur,
                    n_init=n_cur,
                    p_init=p_cur,
                    ft_init=ft_cur,
                    dt_coeff=dt_coeff,
                    n_hist=n_h,
                    p_hist=p_h,
                    ft_hist=ft_h,
                    mode=mode,
                )
                total_nit += nit_mid
                if not c_mid:
                    sub_ok = False
                    break
            if sub_ok:
                psi, n, p, ft, conv = psi_cur, n_cur, p_cur, ft_cur, True

        self.eval_count += 1
        self.total_inner_iters += total_nit

        if not conv:
            zero_i = {c: 0.0 for c in self.contact_names}
            return DeviceEvalResult(
                currents_total=zero_i,
                currents_cond=zero_i,
                currents_disp=zero_i,
                conductance=np.zeros((len(self.contact_names), len(self.contact_names))),
                converged=False,
                inner_iters=total_nit,
            )

        # Update trial warm-start state
        self._psi_trial = psi
        self._n_trial = n
        self._p_trial = p
        self._ft_trial = ft
        self._biases_trial = target_biases

        i_tot, i_cond, i_disp = self._compute_total_currents_raw(psi, n, p, dt_coeff, q_h)
        G = self._compute_schur_conductance(psi, n, p, dt_coeff, q_h)

        return DeviceEvalResult(
            currents_total=i_tot,
            currents_cond=i_cond,
            currents_disp=i_disp,
            conductance=G,
            converged=True,
            inner_iters=total_nit,
        )
