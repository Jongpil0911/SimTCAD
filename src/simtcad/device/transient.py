"""2D Transient Drift-Diffusion and SRH Trap Dynamics Solver for SimTCAD.

Implements clean-room finite-volume time-domain semiconductor device simulation:
  - Coupled Poisson + electron/hole continuity with dn/dt and dp/dt storage terms
  - Implicit time integrators:
      * BDF1 (Backward Euler)
      * TR-BDF2 (Bank, Coughran, Fichtner, Grosse, Rose, Smith, IEEE Trans. CAD 1985)
  - Adaptive time-stepping via local truncation error (LTE) control and breakpoint alignment
  - Time-dependent contact voltage waveforms: constant, ramp, pulse, piecewise-linear (PWL)
  - Exact discrete terminal currents including conduction + displacement current (dQ/dt)
  - Dynamic SRH bulk trap occupancy rate equations:
      df_t/dt = c_n * n * (1 - f_t) - e_n * f_t - c_p * p * f_t + e_p * (1 - f_t)
    solved via exact local Schur-complement condensation inside each Newton step,
    preserving exact discrete total current conservation (KCL) and steady-state consistency.

References:
  - R. E. Bank, W. M. Coughran, W. Fichtner, E. H. Grosse, D. J. Rose, R. K. Smith,
    "Transient Simulation of Silicon Devices and Circuits,"
    IEEE Trans. Electron Devices, vol. ED-32, no. 10, pp. 1992-2007, Oct. 1985.
  - W. Shockley and W. T. Read, "Statistics of the Recombinations of Holes and Electrons,"
    Phys. Rev., vol. 87, no. 5, pp. 835-842, Sept. 1952.
  - S. Selberherr, "Analysis and Simulation of Semiconductor Devices," Springer, 1984.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Protocol, Sequence

import numpy as np
from scipy import sparse

from simtcad.constants import Q_E, MaterialParams
from simtcad.device.statistics import (
    auger_recombination_fd,
    degeneracy_quantities,
    scharfetter_gummel_fd_edges,
    srh_recombination_fd,
)
from simtcad.device.physics import (
    auger_recombination,
    bernoulli,
    bernoulli_deriv,
    srh_recombination,
)
from simtcad.device.solver2d import DeviceSolver2D


# ---------------------------------------------------------------------------
# Time-dependent contact voltage waveforms
# ---------------------------------------------------------------------------

class Waveform(Protocol):
    """Protocol for time-dependent terminal bias waveforms."""

    def __call__(self, t: float) -> float: ...

    def breakpoints(self) -> list[float]: ...


@dataclass(frozen=True)
class ConstantWaveform:
    """Constant DC bias V(t) = value."""

    value: float

    def __call__(self, t: float) -> float:
        return float(self.value)

    def breakpoints(self) -> list[float]:
        return []


@dataclass(frozen=True)
class RampWaveform:
    """Linear voltage ramp from v_start to v_end between t_start and t_end."""

    v_start: float
    v_end: float
    t_start: float = 0.0
    t_end: float = 1.0e-9

    def __call__(self, t: float) -> float:
        if t <= self.t_start:
            return float(self.v_start)
        if t >= self.t_end or self.t_end <= self.t_start:
            return float(self.v_end)
        frac = (t - self.t_start) / (self.t_end - self.t_start)
        return float(self.v_start + frac * (self.v_end - self.v_start))

    def breakpoints(self) -> list[float]:
        return [float(self.t_start), float(self.t_end)]


@dataclass(frozen=True)
class PulseWaveform:
    """Trapezoidal voltage pulse (single or periodic)."""

    v_low: float
    v_high: float
    t_delay: float = 0.0
    t_rise: float = 1.0e-10
    t_width: float = 1.0e-8
    t_fall: float = 1.0e-10
    period: float | None = None

    def __call__(self, t: float) -> float:
        if t < self.t_delay:
            return float(self.v_low)
        tau = t - self.t_delay
        if self.period is not None and self.period > 0.0:
            tau = tau % self.period
        if tau < self.t_rise:
            if self.t_rise <= 0.0:
                return float(self.v_high)
            return float(self.v_low + (self.v_high - self.v_low) * (tau / self.t_rise))
        tau -= self.t_rise
        if tau < self.t_width:
            return float(self.v_high)
        tau -= self.t_width
        if tau < self.t_fall:
            if self.t_fall <= 0.0:
                return float(self.v_low)
            return float(self.v_high + (self.v_low - self.v_high) * (tau / self.t_fall))
        return float(self.v_low)

    def breakpoints(self) -> list[float]:
        t0 = float(self.t_delay)
        t1 = t0 + float(self.t_rise)
        t2 = t1 + float(self.t_width)
        t3 = t2 + float(self.t_fall)
        return sorted({t0, t1, t2, t3})


@dataclass(frozen=True)
class PiecewiseLinearWaveform:
    """Piecewise-linear (PWL) voltage waveform defined by (time, voltage) pairs."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.points) < 1:
            raise ValueError("PiecewiseLinearWaveform requires at least one (t, V) point")
        pts = tuple(sorted((float(t), float(v)) for t, v in self.points))
        object.__setattr__(self, "points", pts)

    def __call__(self, t: float) -> float:
        pts = self.points
        if t <= pts[0][0]:
            return pts[0][1]
        if t >= pts[-1][0]:
            return pts[-1][1]
        for i in range(len(pts) - 1):
            t0, v0 = pts[i]
            t1, v1 = pts[i + 1]
            if t0 <= t <= t1:
                if t1 <= t0:
                    return v1
                return v0 + (v1 - v0) * ((t - t0) / (t1 - t0))
        return pts[-1][1]

    def breakpoints(self) -> list[float]:
        return [t for t, _ in self.points]


BiasSpec = float | int | Waveform | Callable[[float], float]


def eval_bias_schedule(
    schedule: dict[str, BiasSpec],
    contacts: Sequence[str],
    t: float,
) -> dict[str, float]:
    """Evaluate all contact voltages at time t."""
    out: dict[str, float] = {}
    for name in contacts:
        spec = schedule.get(name, 0.0)
        if callable(spec):
            out[name] = float(spec(t))
        else:
            out[name] = float(spec)
    return out


def collect_breakpoints(
    schedule: dict[str, BiasSpec],
    t_start: float,
    t_end: float,
) -> list[float]:
    """Collect sorted unique waveform breakpoints strictly inside (t_start, t_end]."""
    bps: set[float] = {float(t_end)}
    for spec in schedule.values():
        if hasattr(spec, "breakpoints") and callable(spec.breakpoints):
            for bp in spec.breakpoints():
                if t_start < bp <= t_end:
                    bps.add(float(bp))
    return sorted(bps)


# ---------------------------------------------------------------------------
# SRH Trap specification (compatible with main's BulkTrap interface)
# ---------------------------------------------------------------------------

@dataclass
class TrapSpec:
    """Bulk SRH trap specification for steady-state, transient, and AC simulations.

    Interface mirrors main branch's BulkTrap so steady-state and transient trap
    models plug together cleanly:
      - kind: "acceptor" (0 / -1, rho/q = -N_t * f_t) or "donor" (+1 / 0, rho/q = +N_t * (1 - f_t))
      - conc: trap density N_t [cm^-3]
      - energy_eV: trap energy level [eV] relative to ref ("Ec" or "Ev")
      - sigma_n, sigma_p: electron/hole capture cross sections [cm^2]
      - v_th: thermal velocity [cm/s] (default 1.0e7 cm/s at 300 K)
      - node_mask: optional boolean mask of shape (n_nodes,) or (ny, nx)
    """

    name: str = "trap"
    kind: str = "acceptor"          # "acceptor" | "donor"
    conc: float = 1.0e15            # [cm^-3]
    energy_eV: float = 0.56         # [eV] relative to ref
    ref: str = "Ec"                 # "Ec" (E_c - energy_eV) | "Ev" (E_v + energy_eV)
    sigma_n: float = 1.0e-15        # [cm^2]
    sigma_p: float = 1.0e-15        # [cm^2]
    v_th: float = 1.0e7             # [cm/s]
    node_mask: np.ndarray | None = None
    region_ids: tuple[int, ...] = ()  # BulkTrap-compatible region restriction (empty => all semi)

    @classmethod
    def from_bulk_trap(cls, bt: Any) -> "TrapSpec":
        """Build a transient/AC trap spec from a mesh BulkTrap (GaN buffer traps etc.)."""
        return cls(
            name=str(bt.name),
            kind=str(bt.kind),
            conc=float(bt.conc),
            energy_eV=float(bt.energy_eV),
            ref=str(bt.ref),
            sigma_n=float(bt.sigma_n),
            sigma_p=float(bt.sigma_p),
            node_mask=bt.node_mask,
            region_ids=tuple(int(r) for r in (bt.region_ids or ())),
        )

    def __post_init__(self) -> None:
        if self.kind not in ("acceptor", "donor"):
            raise ValueError(f"Trap kind must be 'acceptor' or 'donor', got {self.kind!r}")
        if self.ref not in ("Ec", "Ev"):
            raise ValueError(f"Trap ref must be 'Ec' or 'Ev', got {self.ref!r}")

    def rate_parameters(self, mat: MaterialParams) -> tuple[float, float, float, float]:
        """Return (c_n, c_p, e_n, e_p) consistent with detailed balance n_1t * p_1t = n_i^2.

        Uses N_c / N_v = 2.86 / 3.10 (Si ratio) scaled so that
        sqrt(N_c * N_v) * exp(-E_g / (2 * V_T)) == mat.ni exactly.
        """
        vt = mat.V_T
        ratio = 2.86 / 3.10
        n_eff = mat.ni * math.exp(mat.Eg / (2.0 * vt))
        Nc = n_eff * math.sqrt(ratio)
        Nv = n_eff / math.sqrt(ratio)

        if self.ref == "Ec":
            et_ec = self.energy_eV
            et_ev = max(mat.Eg - self.energy_eV, 0.0)
        else:
            et_ev = self.energy_eV
            et_ec = max(mat.Eg - self.energy_eV, 0.0)

        cn = self.sigma_n * self.v_th
        cp = self.sigma_p * self.v_th
        n1t = Nc * math.exp(-max(-50.0, min(200.0, et_ec / vt)))
        p1t = Nv * math.exp(-max(-50.0, min(200.0, et_ev / vt)))
        en = cn * n1t
        ep = cp * p1t
        return cn, cp, en, ep


def steady_state_trap_occupancy(
    n: np.ndarray,
    p: np.ndarray,
    trap: TrapSpec,
    mat: MaterialParams,
) -> np.ndarray:
    """Compute steady-state SRH trap occupancy f_t in [0, 1]."""
    cn, cp, en, ep = trap.rate_parameters(mat)
    A = cn * n + ep
    B = cn * n + en + cp * p + ep
    return np.clip(A / np.maximum(B, 1.0e-300), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Transient configuration and results
# ---------------------------------------------------------------------------

@dataclass
class TransientConfig:
    """Configuration for 2D transient drift-diffusion simulation."""

    method: str = "tr_bdf2"         # "bdf1" | "tr_bdf2"
    t_start: float = 0.0            # [s]
    t_end: float = 1.0e-6           # [s]
    dt_init: float = 1.0e-12        # [s]
    dt_min: float = 1.0e-15         # [s]
    dt_max: float = 1.0e-8          # [s]
    adaptive: bool = True
    rtol: float = 1.0e-3            # relative LTE tolerance
    atol_psi: float = 1.0e-4        # [V] absolute LTE tolerance for psi
    atol_carrier_frac: float = 1.0e-4  # fraction of N_scale for carrier LTE floor
    atol_ft: float = 1.0e-4         # absolute LTE tolerance for trap occupancy
    max_steps: int = 5000
    max_newton_iter: int = 35
    psi_tol: float = 1.0e-7         # [V] Newton convergence tolerance
    rel_carrier_tol: float = 1.0e-5
    tr_bdf2_gamma: float = 2.0 - math.sqrt(2.0)  # Bank et al. (1985) optimal gamma
    save_snapshots: bool = False    # store full (psi, n, p, ft) at every time step
    snapshot_stride: int = 1
    verbose: bool = False


@dataclass
class TransientSnapshot:
    """Full 2D field snapshot at a single time point."""

    t: float
    psi: np.ndarray                 # (ny, nx) [V]
    n: np.ndarray                   # (ny, nx) [cm^-3]
    p: np.ndarray                   # (ny, nx) [cm^-3]
    ft: list[np.ndarray] = field(default_factory=list)  # list of (n_si,) trap occupancies


@dataclass
class TransientResult:
    """Time-domain simulation output."""

    t: np.ndarray                               # shape (n_steps,) [s]
    biases: dict[str, np.ndarray]               # terminal -> (n_steps,) [V]
    currents: dict[str, np.ndarray]             # total current = cond + disp [A]
    conduction_currents: dict[str, np.ndarray]  # conduction current [A]
    displacement_currents: dict[str, np.ndarray]  # displacement current dQ/dt [A]
    contact_charges: dict[str, np.ndarray]      # discrete Gauss charge Q_c(t) [C]
    dt_history: np.ndarray
    lte_history: np.ndarray
    newton_iters: np.ndarray
    n_rejected: int
    converged: bool
    method: str
    snapshots: list[TransientSnapshot] = field(default_factory=list)
    trap_mean_occupancy: dict[str, np.ndarray] = field(default_factory=dict)


def mesh_bulk_traps(mesh: Any) -> list[TrapSpec]:
    """Return the mesh's steady-state BulkTrap definitions as TrapSpec objects."""
    return [TrapSpec.from_bulk_trap(bt) for bt in getattr(mesh, "bulk_traps", []) or [] if bt.conc > 0.0]


def trap_region_node_mask(mesh: Any, region_ids: tuple[int, ...]) -> np.ndarray:
    """Nodes touching at least one cell whose region id is in region_ids (same rule as DC solver)."""
    ny, nx = mesh.ny, mesh.nx
    cm = np.isin(mesh.cell_region, list(region_ids))
    touch = np.zeros((ny, nx), dtype=bool)
    touch[:-1, :-1] |= cm
    touch[:-1, 1:] |= cm
    touch[1:, :-1] |= cm
    touch[1:, 1:] |= cm
    return touch.ravel()


def trap_emission_rates_si(
    solver: Any, trap: TrapSpec, cn: float, cp: float, en: float, ep: float
) -> tuple[Any, Any]:
    """Emission rates e_n, e_p on semiconductor nodes.

    For heterostructure (e.g. AlGaN/GaN) meshes the per-node N_c, N_v and E_g of the
    DC solver's material model are used, so the steady-state limit of the transient
    trap model matches the DC bulk-trap charge of the GaN solver.  Homojunction
    (Si) meshes keep the original scalar rates unchanged.
    """
    s = solver
    if not getattr(s, "is_hetero", False):
        return en, ep
    si = s.si_nodes
    vt = s.V_T
    Nc = s.node_Nc[si]
    Nv = s.node_Nv[si]
    Eg = s.node_Eg[si]
    if trap.ref == "Ec":
        et_ec = np.full(si.size, trap.energy_eV)
    else:
        et_ec = Eg - trap.energy_eV
    et_ev = np.maximum(Eg - et_ec, 0.0)
    n1t = Nc * np.exp(-np.clip(et_ec / vt, -50.0, 200.0))
    p1t = Nv * np.exp(-np.clip(et_ev / vt, -50.0, 200.0))
    return cn * n1t, cp * p1t


# ---------------------------------------------------------------------------
# Compiled trap state for fast vectorized evaluation on silicon nodes
# ---------------------------------------------------------------------------

@dataclass
class _CompiledTrap:
    spec: TrapSpec
    cn: float
    cp: float
    en: float
    ep: float
    Nt_si: np.ndarray               # shape (n_si,) [cm^-3], 0 outside mask
    is_acceptor: bool


# ---------------------------------------------------------------------------
# TransientSolver2D
# ---------------------------------------------------------------------------

class TransientSolver2D:
    """Implicit 2D finite-volume transient drift-diffusion + SRH trap solver.

    Wraps an existing DeviceSolver2D instance without modifying its DC code paths.
    """

    def __init__(
        self,
        solver: DeviceSolver2D,
        traps: Sequence[TrapSpec] | None = None,
        config: TransientConfig | None = None,
    ) -> None:
        self.solver = solver
        self.mesh = solver.mesh
        self.mat = solver.mat
        self.config = config or TransientConfig()
        # traps=None -> inherit the mesh bulk traps (e.g. GaN buffer traps); [] -> explicitly no traps
        self.traps: list[TrapSpec] = list(traps) if traps is not None else mesh_bulk_traps(solver.mesh)
        self._compiled_traps: list[_CompiledTrap] = self._compile_traps(self.traps)

        # Precompute scaling & index arrays matching DeviceSolver2D
        self.n_nodes = solver.n_nodes
        self.si_nodes = solver.si_nodes
        self.n_si = solver.n_si
        self.n_dof = solver.n_dof
        self.V_T = solver.V_T
        self.N_scale = solver.N_scale

        vol_ref = float(np.median(solver.vol_si[solver.is_si]))
        self._s_pois = 1.0 / (Q_E * self.N_scale * vol_ref)
        D_ref = max(self.mat.mu_n0 * self.V_T, 1.0)
        self._s_cont = 1.0 / (Q_E * D_ref * self.N_scale)

        self._eu_si = solver.node_to_si[solver.si_edge_u]
        self._ev_si = solver.node_to_si[solver.si_edge_v]
        self._ohmic_si_idx = np.where(solver.ohmic_node_mask[self.si_nodes])[0]
        self._dir_psi_idx = np.where(solver.psi_dirichlet_mask)[0]

        self._dir_dof_mask = np.zeros(self.n_dof, dtype=bool)
        self._dir_dof_mask[self._dir_psi_idx] = True
        self._dir_dof_mask[self.n_nodes + self._ohmic_si_idx] = True
        self._dir_dof_mask[self.n_nodes + self.n_si + self._ohmic_si_idx] = True
        self._dir_dofs = np.where(self._dir_dof_mask)[0]

        # Active trap state (list of length len(traps), each shape (n_si,))
        self.ft: list[np.ndarray] = []

    def _compile_traps(self, traps: Sequence[TrapSpec]) -> list[_CompiledTrap]:
        compiled: list[_CompiledTrap] = []
        s = self.solver
        for tr in traps:
            cn, cp, en, ep = tr.rate_parameters(self.mat)
            en, ep = trap_emission_rates_si(s, tr, cn, cp, en, ep)
            if tr.node_mask is not None:
                mask = np.asarray(tr.node_mask, dtype=bool).ravel()
                if mask.size != s.n_nodes:
                    raise ValueError(
                        f"Trap {tr.name!r} node_mask size {mask.size} != n_nodes {s.n_nodes}"
                    )
                Nt_si = np.where(mask[s.si_nodes], tr.conc, 0.0)
            else:
                Nt_si = np.full(s.n_si, tr.conc, dtype=np.float64)
            if tr.region_ids:
                rmask = trap_region_node_mask(s.mesh, tr.region_ids)
                Nt_si = np.where(rmask[s.si_nodes], Nt_si, 0.0)
            # Do not let ohmic Dirichlet nodes accumulate spurious trap charge
            Nt_si = np.where(s.ohmic_node_mask[s.si_nodes], 0.0, Nt_si)
            compiled.append(
                _CompiledTrap(
                    spec=tr,
                    cn=cn,
                    cp=cp,
                    en=en,
                    ep=ep,
                    Nt_si=Nt_si,
                    is_acceptor=(tr.kind == "acceptor"),
                )
            )
        return compiled

    def compute_contact_charges(self, psi: np.ndarray) -> dict[str, float]:
        """Compute discrete Gauss's-law charge Q_c [C] on each contact."""
        s = self.solver
        pu, pv, pc = s.edge_u, s.edge_v, s.edge_pois_coeff
        d_flux = pc * (psi[pu] - psi[pv])
        node_q = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(node_q, pu, d_flux)
        np.add.at(node_q, pv, -d_flux)
        charges: dict[str, float] = {}
        for name, c in self.mesh.contacts.items():
            charges[name] = float(self.mesh.width * np.sum(node_q[c.node_indices]))
        return charges

    def _eval_trap_rates_and_charge(
        self,
        n_si: np.ndarray,
        p_si: np.ndarray,
        ft_list: list[np.ndarray],
        mode: str,
        dt_coeff: float,
        hist_list: list[np.ndarray] | None = None,
    ) -> tuple[
        list[np.ndarray],  # ft_new
        np.ndarray,        # rho_t / q [cm^-3]
        np.ndarray,        # d(rho_t/q)/dn
        np.ndarray,        # d(rho_t/q)/dp
        np.ndarray,        # U_n_total [cm^-3/s]
        np.ndarray,        # dU_n/dn
        np.ndarray,        # dU_n/dp
        np.ndarray,        # U_p_total [cm^-3/s]
        np.ndarray,        # dU_p/dn
        np.ndarray,        # dU_p/dp
    ]:
        """Evaluate implicit trap occupancy f_t^{k+1} via local Schur complement and its exact derivatives.

        The implicit trap equation at each node is:
            c_t * f_t - r_hist = A(n, p) - B(n, p) * f_t
        where:
            A = c_n * n + e_p,   B = c_n * n + e_n + c_p * p + e_p
            mode == "steady": c_t = 0, r_hist = 0  =>  f_t = A / B
            mode == "implicit": c_t = dt_coeff > 0, r_hist = hist_list[m]
                =>  f_t = (r_hist + A) / (c_t + B)
        """
        n_si_len = self.n_si
        rho_q = np.zeros(n_si_len, dtype=np.float64)
        drho_dn = np.zeros(n_si_len, dtype=np.float64)
        drho_dp = np.zeros(n_si_len, dtype=np.float64)
        Un = np.zeros(n_si_len, dtype=np.float64)
        dUn_dn = np.zeros(n_si_len, dtype=np.float64)
        dUn_dp = np.zeros(n_si_len, dtype=np.float64)
        Up = np.zeros(n_si_len, dtype=np.float64)
        dUp_dn = np.zeros(n_si_len, dtype=np.float64)
        dUp_dp = np.zeros(n_si_len, dtype=np.float64)

        ft_new_list: list[np.ndarray] = []

        for m, tr in enumerate(self._compiled_traps):
            A = tr.cn * n_si + tr.ep
            B = tr.cn * n_si + tr.en + tr.cp * p_si + tr.ep
            if mode == "steady":
                denom = np.maximum(B, 1.0e-300)
                ft_new = np.clip(A / denom, 0.0, 1.0)
            else:
                assert hist_list is not None
                denom = np.maximum(dt_coeff + B, 1.0e-300)
                ft_new = np.clip((hist_list[m] + A) / denom, 0.0, 1.0)

            dft_dn = tr.cn * (1.0 - ft_new) / denom
            dft_dp = -tr.cp * ft_new / denom

            Nt = tr.Nt_si
            if tr.is_acceptor:
                rho_q -= Nt * ft_new
            else:
                rho_q += Nt * (1.0 - ft_new)
            drho_dn -= Nt * dft_dn
            drho_dp -= Nt * dft_dp

            # U_n = Nt * (cn * n * (1 - ft) - en * ft)
            # U_p = Nt * (cp * p * ft - ep * (1 - ft))
            Un_m = Nt * (tr.cn * n_si * (1.0 - ft_new) - tr.en * ft_new)
            Up_m = Nt * (tr.cp * p_si * ft_new - tr.ep * (1.0 - ft_new))

            dUn_dn_m = Nt * (tr.cn * (1.0 - ft_new) - (tr.cn * n_si + tr.en) * dft_dn)
            dUn_dp_m = Nt * (-(tr.cn * n_si + tr.en) * dft_dp)

            dUp_dn_m = Nt * ((tr.cp * p_si + tr.ep) * dft_dn)
            dUp_dp_m = Nt * (tr.cp * ft_new + (tr.cp * p_si + tr.ep) * dft_dp)

            Un += Un_m
            dUn_dn += dUn_dn_m
            dUn_dp += dUn_dp_m
            Up += Up_m
            dUp_dn += dUp_dn_m
            dUp_dp += dUp_dp_m

            ft_new_list.append(ft_new)

        return ft_new_list, rho_q, drho_dn, drho_dp, Un, dUn_dn, dUn_dp, Up, dUp_dn, dUp_dp

    def _eval_spatial_rhs(
        self,
        psi: np.ndarray,
        n: np.ndarray,
        p: np.ndarray,
        ft_list: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Evaluate carrier and trap time derivatives (dn/dt, dp/dt, dft/dt) at a given state.

        Used by the TR stage of TR-BDF2 and the Bank et al. (1985) LTE estimator.
        """
        s = self.solver
        vt = self.V_T
        mu_n_e, mu_p_e = s._edge_mobilities(psi)
        eu, ev, ed, ew = s.si_edge_u, s.si_edge_v, s.si_edge_d, s.si_edge_w
        ew_n, ew_p = getattr(s, 'si_edge_w_n', ew), getattr(s, 'si_edge_w_p', ew)
        n_si = n[self.si_nodes]
        p_si = p[self.si_nodes]
        if getattr(s, '_use_fermi', False):
            _, ln_gn_si, gn_si, _, dlgn_si = degeneracy_quantities(n_si, s.node_Nc[self.si_nodes])
            _, ln_gp_si, gp_si, _, dlgp_si = degeneracy_quantities(p_si, s.node_Nv[self.si_nodes])
            delta_n = (psi[ev] - psi[eu] + s.si_edge_dVn) / vt + (ln_gn_si[self._ev_si] - ln_gn_si[self._eu_si])
            delta_p = (psi[ev] - psi[eu] + s.si_edge_dVp) / vt - (ln_gp_si[self._ev_si] - ln_gp_si[self._eu_si])
        else:
            delta_n = (psi[ev] - psi[eu]) / vt
            delta_p = delta_n
        In_uv = (ew_n * Q_E * mu_n_e * vt / ed) * (bernoulli(delta_n) * n[ev] - bernoulli(-delta_n) * n[eu])
        Ip_uv = (ew_p * Q_E * mu_p_e * vt / ed) * (bernoulli(delta_p) * p[eu] - bernoulli(-delta_p) * p[ev])

        div_Jn = np.zeros(self.n_si, dtype=np.float64)
        np.add.at(div_Jn, self._eu_si, In_uv)
        np.add.at(div_Jn, self._ev_si, -In_uv)

        div_Jp = np.zeros(self.n_si, dtype=np.float64)
        np.add.at(div_Jp, self._eu_si, Ip_uv)
        np.add.at(div_Jp, self._ev_si, -Ip_uv)

        R = np.zeros(self.n_si, dtype=np.float64)
        if s.config.enable_srh:
            if getattr(s, '_use_fermi', False):
                r_s, _, _ = srh_recombination_fd(
                    n_si, p_si, s.node_ni[self.si_nodes], s.node_tau_n[self.si_nodes], s.node_tau_p[self.si_nodes],
                    gn_si, gp_si, dlgn_si, dlgp_si,
                )
            else:
                r_s, _, _ = srh_recombination(n_si, p_si, self.mat)
            R += r_s
        if s.config.enable_auger:
            if getattr(s, '_use_fermi', False):
                r_a, _, _ = auger_recombination_fd(
                    n_si, p_si, s.node_ni[self.si_nodes], s.node_Cn[self.si_nodes], s.node_Cp[self.si_nodes],
                    gn_si, gp_si, dlgn_si, dlgp_si,
                )
            else:
                r_a, _, _ = auger_recombination(n_si, p_si, self.mat)
            R += r_a

        Un_t = np.zeros(self.n_si, dtype=np.float64)
        Up_t = np.zeros(self.n_si, dtype=np.float64)
        dft_dt: list[np.ndarray] = []
        for m, tr in enumerate(self._compiled_traps):
            ft_m = ft_list[m]
            Un_m = tr.Nt_si * (tr.cn * n_si * (1.0 - ft_m) - tr.en * ft_m)
            Up_m = tr.Nt_si * (tr.cp * p_si * ft_m - tr.ep * (1.0 - ft_m))
            Un_t += Un_m
            Up_t += Up_m
            H_m = tr.cn * n_si * (1.0 - ft_m) - tr.en * ft_m - tr.cp * p_si * ft_m + tr.ep * (1.0 - ft_m)
            H_m[self._ohmic_si_idx] = 0.0
            dft_dt.append(H_m)

        vol = s.vol_si[self.si_nodes]
        dn_dt = div_Jn / (Q_E * vol) - (R + Un_t)
        dp_dt = -div_Jp / (Q_E * vol) - (R + Up_t)
        dn_dt[self._ohmic_si_idx] = 0.0
        dp_dt[self._ohmic_si_idx] = 0.0
        return dn_dt, dp_dt, dft_dt

    def _solve_implicit_stage(
        self,
        biases: dict[str, float],
        psi_init: np.ndarray,
        n_init: np.ndarray,
        p_init: np.ndarray,
        ft_init: list[np.ndarray],
        dt_coeff: float,
        n_hist: np.ndarray,
        p_hist: np.ndarray,
        ft_hist: list[np.ndarray],
        mode: str = "implicit",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], bool, int]:
        """Solve one implicit nonlinear stage (steady, BDF1, TR, or BDF2) via damped Newton.

        The generalized time-derivative approximation is:
            dn/dt ≈ dt_coeff * n - n_hist
            dp/dt ≈ dt_coeff * p - p_hist
            dft/dt ≈ dt_coeff * ft - ft_hist[m]
        where:
          - Steady state: dt_coeff = 0, mode = "steady"
          - BDF1:  dt_coeff = 1/h, n_hist = n_k / h
          - TR:    dt_coeff = 2/(gamma*h), n_hist = (2/(gamma*h))*n_k + dn_dt_k
          - BDF2:  dt_coeff = (2-gamma)/((1-gamma)*h),
                   n_hist = (1/(gamma*(1-gamma)*h))*n_{k+gamma} - ((1-gamma)/(gamma*h))*n_k
        """
        s = self.solver
        psi_bc, n_bc, p_bc = s._contact_dirichlet_values(biases)
        psi = psi_init.copy()
        n = n_init.copy()
        p = p_init.copy()
        ft_cur = [f.copy() for f in ft_init]

        psi[s.psi_dirichlet_mask] = psi_bc[s.psi_dirichlet_mask]
        n[s.ohmic_node_mask] = n_bc[s.ohmic_node_mask]
        p[s.ohmic_node_mask] = p_bc[s.ohmic_node_mask]

        vt = self.V_T
        Ns = self.N_scale
        n_nodes = self.n_nodes
        n_si = self.n_si
        n_dof = self.n_dof
        s_pois = self._s_pois
        s_cont = self._s_cont

        pu, pv, pc = s.edge_u, s.edge_v, s.edge_pois_coeff
        eu, ev, ed, ew = s.si_edge_u, s.si_edge_v, s.si_edge_d, s.si_edge_w
        ew_n, ew_p = getattr(s, 'si_edge_w_n', ew), getattr(s, 'si_edge_w_p', ew)
        eu_si = self._eu_si
        ev_si = self._ev_si
        si_nodes = self.si_nodes
        vol_si = s.vol_si[si_nodes]
        off_n = n_nodes
        off_p = n_nodes + n_si
        idx_n_all = off_n + np.arange(n_si)
        idx_p_all = off_p + np.arange(n_si)

        converged = False
        it = 0
        has_traps = len(self._compiled_traps) > 0

        for it in range(1, self.config.max_newton_iter + 1):
            mu_n_e, mu_p_e = s._edge_mobilities(psi)
            Dn_e = mu_n_e * vt
            Dp_e = mu_p_e * vt

            n_si_val = n[si_nodes]
            p_si_val = p[si_nodes]
            if getattr(s, '_use_fermi', False):
                _, ln_gn_si, gn_si, _, dlgn_si = degeneracy_quantities(n_si_val, s.node_Nc[si_nodes])
                _, ln_gp_si, gp_si, _, dlgp_si = degeneracy_quantities(p_si_val, s.node_Nv[si_nodes])
                (
                    In_uv, dIn_dpsi_u, dIn_dpsi_v, dIn_dn_u, dIn_dn_v,
                    Ip_uv, dIp_dpsi_u, dIp_dpsi_v, dIp_dp_u, dIp_dp_v,
                ) = scharfetter_gummel_fd_edges(
                    psi[eu], psi[ev], n[eu], n[ev], p[eu], p[ev],
                    ln_gn_si[eu_si], ln_gn_si[ev_si], dlgn_si[eu_si], dlgn_si[ev_si],
                    ln_gp_si[eu_si], ln_gp_si[ev_si], dlgp_si[eu_si], dlgp_si[ev_si],
                    s.si_edge_dVn, s.si_edge_dVp, mu_n_e, mu_p_e, ew_n, ed, vt,
                )
                if np.any(ew_p != ew_n):
                    (
                        _a, _b, _c, _d, _e,
                        Ip_uv, dIp_dpsi_u, dIp_dpsi_v, dIp_dp_u, dIp_dp_v,
                    ) = scharfetter_gummel_fd_edges(
                        psi[eu], psi[ev], n[eu], n[ev], p[eu], p[ev],
                        ln_gn_si[eu_si], ln_gn_si[ev_si], dlgn_si[eu_si], dlgn_si[ev_si],
                        ln_gp_si[eu_si], ln_gp_si[ev_si], dlgp_si[eu_si], dlgp_si[ev_si],
                        s.si_edge_dVn, s.si_edge_dVp, mu_n_e, mu_p_e, ew_p, ed, vt,
                    )
            else:
                delta = (psi[ev] - psi[eu]) / vt
                Bp = bernoulli(delta)
                Bm = bernoulli(-delta)
                dBp = bernoulli_deriv(delta)
                dBm = bernoulli_deriv(-delta)
                kn = ew_n * Q_E * Dn_e / ed
                In_uv = kn * (Bp * n[ev] - Bm * n[eu])
                dIn_ddelta = kn * (dBp * n[ev] + dBm * n[eu])
                dIn_dpsi_v = dIn_ddelta / vt
                dIn_dpsi_u = -dIn_dpsi_v
                dIn_dn_v = kn * Bp
                dIn_dn_u = -kn * Bm
                kp = ew_p * Q_E * Dp_e / ed
                Ip_uv = kp * (Bp * p[eu] - Bm * p[ev])
                dIp_ddelta = kp * (dBp * p[eu] + dBm * p[ev])
                dIp_dpsi_v = dIp_ddelta / vt
                dIp_dpsi_u = -dIp_dpsi_v
                dIp_dp_u = kp * Bp
                dIp_dp_v = -kp * Bm

            R = np.zeros(n_si, dtype=np.float64)
            dR_dn = np.zeros(n_si, dtype=np.float64)
            dR_dp = np.zeros(n_si, dtype=np.float64)
            if s.config.enable_srh:
                if getattr(s, '_use_fermi', False):
                    r_s, drn_s, drp_s = srh_recombination_fd(
                        n_si_val, p_si_val, s.node_ni[si_nodes], s.node_tau_n[si_nodes], s.node_tau_p[si_nodes],
                        gn_si, gp_si, dlgn_si, dlgp_si,
                    )
                else:
                    r_s, drn_s, drp_s = srh_recombination(n_si_val, p_si_val, self.mat)
                R += r_s
                dR_dn += drn_s
                dR_dp += drp_s
            if s.config.enable_auger:
                if getattr(s, '_use_fermi', False):
                    r_a, drn_a, drp_a = auger_recombination_fd(
                        n_si_val, p_si_val, s.node_ni[si_nodes], s.node_Cn[si_nodes], s.node_Cp[si_nodes],
                        gn_si, gp_si, dlgn_si, dlgp_si,
                    )
                else:
                    r_a, drn_a, drp_a = auger_recombination(n_si_val, p_si_val, self.mat)
                R += r_a
                dR_dn += drn_a
                dR_dp += drp_a

            if has_traps:
                (
                    ft_cur,
                    rho_t_q,
                    drho_t_dn,
                    drho_t_dp,
                    Un_t,
                    dUn_t_dn,
                    dUn_t_dp,
                    Up_t,
                    dUp_t_dn,
                    dUp_t_dp,
                ) = self._eval_trap_rates_and_charge(
                    n_si_val, p_si_val, ft_cur, mode=mode, dt_coeff=dt_coeff, hist_list=ft_hist
                )
            else:
                rho_t_q = np.zeros(n_si, dtype=np.float64)
                drho_t_dn = np.zeros(n_si, dtype=np.float64)
                drho_t_dp = np.zeros(n_si, dtype=np.float64)
                Un_t = np.zeros(n_si, dtype=np.float64)
                dUn_t_dn = np.zeros(n_si, dtype=np.float64)
                dUn_t_dp = np.zeros(n_si, dtype=np.float64)
                Up_t = np.zeros(n_si, dtype=np.float64)
                dUp_t_dn = np.zeros(n_si, dtype=np.float64)
                dUp_t_dp = np.zeros(n_si, dtype=np.float64)

            # Residuals
            F_psi = np.zeros(n_nodes, dtype=np.float64)
            pois_flux = pc * (psi[pu] - psi[pv])
            np.add.at(F_psi, pu, pois_flux)
            np.add.at(F_psi, pv, -pois_flux)
            F_psi[si_nodes] -= Q_E * vol_si * (p_si_val - n_si_val + s.net_dop[si_nodes] + rho_t_q)
            F_psi *= s_pois

            F_n = np.zeros(n_si, dtype=np.float64)
            np.add.at(F_n, eu_si, In_uv)
            np.add.at(F_n, ev_si, -In_uv)
            F_n -= Q_E * vol_si * (R + Un_t)
            if dt_coeff > 0.0:
                F_n -= Q_E * vol_si * (dt_coeff * n_si_val - n_hist)
            F_n *= s_cont

            F_p = np.zeros(n_si, dtype=np.float64)
            np.add.at(F_p, eu_si, Ip_uv)
            np.add.at(F_p, ev_si, -Ip_uv)
            F_p += Q_E * vol_si * (R + Up_t)
            if dt_coeff > 0.0:
                F_p += Q_E * vol_si * (dt_coeff * p_si_val - p_hist)
            F_p *= s_cont

            F_psi[self._dir_psi_idx] = (psi[self._dir_psi_idx] - psi_bc[self._dir_psi_idx]) / vt
            F_n[self._ohmic_si_idx] = (
                n_si_val[self._ohmic_si_idx] - n_bc[si_nodes[self._ohmic_si_idx]]
            ) / Ns
            F_p[self._ohmic_si_idx] = (
                p_si_val[self._ohmic_si_idx] - p_bc[si_nodes[self._ohmic_si_idx]]
            ) / Ns

            F = np.concatenate([F_psi, F_n, F_p])

            # Analytical Jacobian
            rows_l, cols_l, vals_l = [], [], []

            def add_blk(r: np.ndarray, c_: np.ndarray, v_: np.ndarray) -> None:
                rows_l.append(r)
                cols_l.append(c_)
                vals_l.append(v_)

            c_sc = pc * vt * s_pois
            add_blk(pu, pu, c_sc)
            add_blk(pv, pv, c_sc)
            add_blk(pu, pv, -c_sc)
            add_blk(pv, pu, -c_sc)

            q_vol_Ns = Q_E * vol_si * Ns * s_pois
            add_blk(si_nodes, idx_n_all, q_vol_Ns * (1.0 - drho_t_dn))
            add_blk(si_nodes, idx_p_all, q_vol_Ns * (-1.0 - drho_t_dp))

            r_eu_n = off_n + eu_si
            r_ev_n = off_n + ev_si
            add_blk(r_eu_n, eu, dIn_dpsi_u * vt * s_cont)
            add_blk(r_eu_n, ev, dIn_dpsi_v * vt * s_cont)
            add_blk(r_ev_n, eu, -dIn_dpsi_u * vt * s_cont)
            add_blk(r_ev_n, ev, -dIn_dpsi_v * vt * s_cont)
            add_blk(r_eu_n, r_eu_n, dIn_dn_u * Ns * s_cont)
            add_blk(r_eu_n, r_ev_n, dIn_dn_v * Ns * s_cont)
            add_blk(r_ev_n, r_eu_n, -dIn_dn_u * Ns * s_cont)
            add_blk(r_ev_n, r_ev_n, -dIn_dn_v * Ns * s_cont)

            rec_sc = Q_E * vol_si * Ns * s_cont
            add_blk(idx_n_all, idx_n_all, -rec_sc * (dR_dn + dUn_t_dn + dt_coeff))
            add_blk(idx_n_all, idx_p_all, -rec_sc * (dR_dp + dUn_t_dp))

            r_eu_p = off_p + eu_si
            r_ev_p = off_p + ev_si
            add_blk(r_eu_p, eu, dIp_dpsi_u * vt * s_cont)
            add_blk(r_eu_p, ev, dIp_dpsi_v * vt * s_cont)
            add_blk(r_ev_p, eu, -dIp_dpsi_u * vt * s_cont)
            add_blk(r_ev_p, ev, -dIp_dpsi_v * vt * s_cont)
            add_blk(r_eu_p, r_eu_p, dIp_dp_u * Ns * s_cont)
            add_blk(r_eu_p, r_ev_p, dIp_dp_v * Ns * s_cont)
            add_blk(r_ev_p, r_eu_p, -dIp_dp_u * Ns * s_cont)
            add_blk(r_ev_p, r_ev_p, -dIp_dp_v * Ns * s_cont)

            add_blk(idx_p_all, idx_n_all, rec_sc * (dR_dn + dUp_t_dn))
            add_blk(idx_p_all, idx_p_all, rec_sc * (dR_dp + dUp_t_dp + dt_coeff))

            rows_all = np.concatenate(rows_l)
            cols_all = np.concatenate(cols_l)
            vals_all = np.concatenate(vals_l)

            keep = ~self._dir_dof_mask[rows_all]
            rows_final = np.concatenate([rows_all[keep], self._dir_dofs])
            cols_final = np.concatenate([cols_all[keep], self._dir_dofs])
            vals_final = np.concatenate([vals_all[keep], np.ones(self._dir_dofs.size)])

            J = sparse.coo_matrix((vals_final, (rows_final, cols_final)), shape=(n_dof, n_dof)).tocsc()
            self._last_jacobian = J
            dx = s._linsolve(J, -F)
            if not np.all(np.isfinite(dx)):
                return psi, n, p, ft_cur, False, it

            dpsi = dx[:n_nodes] * vt
            dn = dx[off_n:off_p] * Ns
            dp = dx[off_p:] * Ns

            max_dpsi_vt = float(np.max(np.abs(dpsi)) / vt)
            alpha = 1.0
            if max_dpsi_vt > s.config.max_psi_step_vt:
                alpha = s.config.max_psi_step_vt / max_dpsi_vt
            if max_dpsi_vt > 2.0:
                dpsi_damped = np.sign(dpsi) * vt * np.log1p(np.abs(dpsi) / vt)
            else:
                dpsi_damped = alpha * dpsi

            psi = psi + dpsi_damped
            n_new = n[si_nodes] + alpha * dn
            p_new = p[si_nodes] + alpha * dp
            n_new = np.where(n_new > 0.0, n_new, np.maximum(0.1 * n[si_nodes], 1.0e-12))
            p_new = np.where(p_new > 0.0, p_new, np.maximum(0.1 * p[si_nodes], 1.0e-12))
            n[si_nodes] = n_new
            p[si_nodes] = p_new

            psi[self._dir_psi_idx] = psi_bc[self._dir_psi_idx]
            n[s.ohmic_node_mask] = n_bc[s.ohmic_node_mask]
            p[s.ohmic_node_mask] = p_bc[s.ohmic_node_mask]

            psi_err = float(np.max(np.abs(dpsi)))
            rel_n = float(np.max(np.abs(dn) / np.maximum(n[si_nodes], 1.0)))
            rel_p = float(np.max(np.abs(dp) / np.maximum(p[si_nodes], 1.0)))

            if psi_err < self.config.psi_tol and max(rel_n, rel_p) < self.config.rel_carrier_tol:
                if has_traps:
                    # Refresh ft_cur at converged (n, p)
                    ft_cur, *_ = self._eval_trap_rates_and_charge(
                        n[si_nodes], p[si_nodes], ft_cur, mode=mode, dt_coeff=dt_coeff, hist_list=ft_hist
                    )
                converged = True
                break

        return psi, n, p, ft_cur, converged, it

    def solve_dc_with_traps(self, biases: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], bool]:
        """Solve steady-state DC bias point including steady-state SRH trap charge."""
        s = self.solver
        if not s._initialized:
            s.solve_equilibrium({name: 0.0 for name in self.mesh.contacts})
        if not self._compiled_traps:
            res = s.solve_bias(biases)
            self.ft = []
            return s.psi.copy(), s.n.copy(), s.p.copy(), [], res.converged

        ft0 = [
            steady_state_trap_occupancy(s.n[self.si_nodes], s.p[self.si_nodes], tr.spec, self.mat)
            for tr in self._compiled_traps
        ]
        zeros = np.zeros(self.n_si, dtype=np.float64)
        psi, n, p, ft_out, conv, _ = self._solve_implicit_stage(
            biases=biases,
            psi_init=s.psi,
            n_init=s.n,
            p_init=s.p,
            ft_init=ft0,
            dt_coeff=0.0,
            n_hist=zeros,
            p_hist=zeros,
            ft_hist=[zeros for _ in self._compiled_traps],
            mode="steady",
        )
        if conv:
            s.psi, s.n, s.p = psi.copy(), n.copy(), p.copy()
            self.ft = [f.copy() for f in ft_out]
        return psi, n, p, ft_out, conv

    def _compute_lte_norm(
        self,
        lte_n: np.ndarray,
        lte_p: np.ndarray,
        lte_ft: list[np.ndarray],
        n_si: np.ndarray,
        p_si: np.ndarray,
        ft_list: list[np.ndarray],
    ) -> float:
        """Compute weighted RMS normalized LTE across carriers and traps."""
        cfg = self.config
        atol_c = cfg.atol_carrier_frac * self.N_scale
        free = np.ones(self.n_si, dtype=bool)
        free[self._ohmic_si_idx] = False
        if not np.any(free):
            return 0.0

        err_n = lte_n[free] / (atol_c + cfg.rtol * np.abs(n_si[free]))
        err_p = lte_p[free] / (atol_c + cfg.rtol * np.abs(p_si[free]))
        sq_sum = float(np.sum(err_n * err_n) + np.sum(err_p * err_p))
        count = 2 * int(np.sum(free))

        for m, l_ft in enumerate(lte_ft):
            active = (self._compiled_traps[m].Nt_si > 0.0) & free
            if np.any(active):
                ef = l_ft[active] / (cfg.atol_ft + cfg.rtol * np.abs(ft_list[m][active]))
                sq_sum += float(np.sum(ef * ef))
                count += int(np.sum(active))

        return math.sqrt(sq_sum / max(count, 1))

    def run(
        self,
        bias_schedule: dict[str, BiasSpec],
        initialize_dc: bool = True,
        initial_ft: list[np.ndarray] | None = None,
    ) -> TransientResult:
        """Run a transient simulation from config.t_start to config.t_end.

        Args:
            bias_schedule: mapping from contact name to constant float or Waveform callable V(t).
            initialize_dc: if True, solve steady-state DC at t_start before time stepping.
            initial_ft: optional explicit initial trap occupancies (list of arrays of shape (n_si,)),
                useful for deep-level transient spectroscopy (DLTS) / trap emission tests.
        """
        cfg = self.config
        method = cfg.method.lower()
        if method not in ("bdf1", "tr_bdf2"):
            raise ValueError(f"Unknown transient method {cfg.method!r} (expected 'bdf1' or 'tr_bdf2')")

        s = self.solver
        contact_names = list(self.mesh.contacts.keys())
        t_cur = float(cfg.t_start)
        t_end = float(cfg.t_end)
        if t_end <= t_cur:
            raise ValueError(f"t_end ({t_end}) must be > t_start ({t_cur})")

        biases_0 = eval_bias_schedule(bias_schedule, contact_names, t_cur)
        if initialize_dc:
            if not s._initialized:
                s.solve_equilibrium({name: 0.0 for name in contact_names})
            psi, n, p, ft, dc_ok = self.solve_dc_with_traps(biases_0)
            if not dc_ok:
                # Try gentle ramp from equilibrium to initial biases
                s.solve_equilibrium({name: 0.0 for name in contact_names})
                for frac in np.linspace(0.2, 1.0, 5):
                    b_step = {k: v * float(frac) for k, v in biases_0.items()}
                    psi, n, p, ft, dc_ok = self.solve_dc_with_traps(b_step)
        else:
            if not s._initialized:
                s.solve_equilibrium(biases_0)
            psi, n, p = s.psi.copy(), s.n.copy(), s.p.copy()
            if self._compiled_traps:
                ft = [
                    steady_state_trap_occupancy(n[self.si_nodes], p[self.si_nodes], tr.spec, self.mat)
                    for tr in self._compiled_traps
                ]
            else:
                ft = []

        if initial_ft is not None:
            if len(initial_ft) != len(self._compiled_traps):
                raise ValueError("initial_ft length must match number of traps")
            ft = [np.asarray(f, dtype=np.float64).copy() for f in initial_ft]

        self.ft = [f.copy() for f in ft]

        # Compute initial diagnostics at t_start
        q_cur = self.compute_contact_charges(psi)
        i_cond_0 = s._compute_contact_currents(psi, n, p)
        dn_dt_cur, dp_dt_cur, dft_dt_cur = self._eval_spatial_rhs(psi, n, p, ft)

        t_list: list[float] = [t_cur]
        biases_hist: dict[str, list[float]] = {c: [biases_0[c]] for c in contact_names}
        i_tot_hist: dict[str, list[float]] = {c: [i_cond_0[c]] for c in contact_names}
        i_cond_hist: dict[str, list[float]] = {c: [i_cond_0[c]] for c in contact_names}
        i_disp_hist: dict[str, list[float]] = {c: [0.0] for c in contact_names}
        q_hist: dict[str, list[float]] = {c: [q_cur[c]] for c in contact_names}
        dt_hist: list[float] = [0.0]
        lte_hist: list[float] = [0.0]
        newton_hist: list[int] = [0]
        trap_mean_hist: dict[str, list[float]] = {}
        for m, tr in enumerate(self._compiled_traps):
            active = tr.Nt_si > 0.0
            mean_val = float(np.mean(ft[m][active])) if np.any(active) else 0.0
            trap_mean_hist[tr.spec.name] = [mean_val]

        snapshots: list[TransientSnapshot] = []
        if cfg.save_snapshots:
            snapshots.append(
                TransientSnapshot(
                    t=t_cur,
                    psi=psi.reshape(self.mesh.ny, self.mesh.nx).copy(),
                    n=n.reshape(self.mesh.ny, self.mesh.nx).copy(),
                    p=p.reshape(self.mesh.ny, self.mesh.nx).copy(),
                    ft=[f.copy() for f in ft],
                )
            )

        breakpoints = collect_breakpoints(bias_schedule, t_cur, t_end)
        bp_idx = 0

        dt = min(float(cfg.dt_init), float(cfg.dt_max), t_end - t_cur)
        gamma = float(cfg.tr_bdf2_gamma)
        # Bank et al. (1985) Eq. (28) LTE constant 2*C_err
        k_trbdf2 = (3.0 * gamma * gamma - 4.0 * gamma + 2.0) / (6.0 * (2.0 - gamma))

        n_rejected = 0
        step_count = 0
        overall_ok = True

        # Previous step derivatives for BDF1 LTE estimation
        prev_dn_dt = dn_dt_cur.copy()
        prev_dp_dt = dp_dt_cur.copy()
        prev_dft_dt = [d.copy() for d in dft_dt_cur]
        has_prev_bdf1 = False

        while t_cur < t_end - 1.0e-15 * max(1.0, abs(t_end)) and step_count < cfg.max_steps:
            # Advance breakpoint pointer past t_cur
            while bp_idx < len(breakpoints) and breakpoints[bp_idx] <= t_cur + 1.0e-15 * max(1.0, abs(t_end)):
                bp_idx += 1
            next_bp = breakpoints[bp_idx] if bp_idx < len(breakpoints) else t_end

            hit_bp = False
            h = min(dt, cfg.dt_max)
            if t_cur + h >= next_bp - 1.0e-15 * max(1.0, abs(next_bp)):
                h = next_bp - t_cur
                hit_bp = True
            if h <= 0.0:
                break

            if method == "bdf1":
                t_next = t_cur + h
                biases_next = eval_bias_schedule(bias_schedule, contact_names, t_next)
                c1 = 1.0 / h
                n_h = c1 * n[self.si_nodes]
                p_h = c1 * p[self.si_nodes]
                ft_h = [c1 * f for f in ft]

                psi_1, n_1, p_1, ft_1, conv, nit = self._solve_implicit_stage(
                    biases=biases_next,
                    psi_init=psi,
                    n_init=n,
                    p_init=p,
                    ft_init=ft,
                    dt_coeff=c1,
                    n_hist=n_h,
                    p_hist=p_h,
                    ft_hist=ft_h,
                    mode="implicit",
                )

                if not conv:
                    n_rejected += 1
                    dt = 0.5 * h
                    if dt < cfg.dt_min:
                        overall_ok = False
                        break
                    continue

                dn_dt_1 = (n_1[self.si_nodes] - n[self.si_nodes]) / h
                dp_dt_1 = (p_1[self.si_nodes] - p[self.si_nodes]) / h
                dft_dt_1 = [(ft_1[m] - ft[m]) / h for m in range(len(ft))]

                if cfg.adaptive and has_prev_bdf1:
                    lte_n = 0.5 * h * (dn_dt_1 - prev_dn_dt)
                    lte_p = 0.5 * h * (dp_dt_1 - prev_dp_dt)
                    lte_ft = [0.5 * h * (dft_dt_1[m] - prev_dft_dt[m]) for m in range(len(ft))]
                    lte_norm = self._compute_lte_norm(
                        lte_n, lte_p, lte_ft, n_1[self.si_nodes], p_1[self.si_nodes], ft_1
                    )
                else:
                    lte_norm = 0.0

                if cfg.adaptive and lte_norm > 1.0 and h > cfg.dt_min * 1.01:
                    n_rejected += 1
                    factor = max(0.2, min(0.5, 0.85 * (lte_norm ** -0.5)))
                    dt = max(cfg.dt_min, h * factor)
                    continue

                # Accept BDF1 step
                q_next = self.compute_contact_charges(psi_1)
                i_cond_next = s._compute_contact_currents(psi_1, n_1, p_1)
                i_disp_next = {c: (q_next[c] - q_cur[c]) / h for c in contact_names}
                i_tot_next = {c: i_cond_next[c] + i_disp_next[c] for c in contact_names}

                psi, n, p, ft = psi_1, n_1, p_1, ft_1
                q_cur = q_next
                prev_dn_dt, prev_dp_dt, prev_dft_dt = dn_dt_1, dp_dt_1, dft_dt_1
                has_prev_bdf1 = True
                t_cur = t_next
                step_count += 1

                if cfg.adaptive and not hit_bp:
                    if lte_norm > 1.0e-12:
                        factor = max(0.5, min(2.0, 0.9 * (lte_norm ** -0.5)))
                    else:
                        factor = 2.0
                    dt = min(cfg.dt_max, max(cfg.dt_min, h * factor))

            else:
                # TR-BDF2 (Bank et al. 1985)
                # Stage 1: Trapezoidal rule from t_cur to t_g = t_cur + gamma * h
                t_g = t_cur + gamma * h
                biases_g = eval_bias_schedule(bias_schedule, contact_names, t_g)
                c_tr = 2.0 / (gamma * h)
                n_h_tr = c_tr * n[self.si_nodes] + dn_dt_cur
                p_h_tr = c_tr * p[self.si_nodes] + dp_dt_cur
                ft_h_tr = [c_tr * ft[m] + dft_dt_cur[m] for m in range(len(ft))]

                psi_g, n_g, p_g, ft_g, conv_g, nit_g = self._solve_implicit_stage(
                    biases=biases_g,
                    psi_init=psi,
                    n_init=n,
                    p_init=p,
                    ft_init=ft,
                    dt_coeff=c_tr,
                    n_hist=n_h_tr,
                    p_hist=p_h_tr,
                    ft_hist=ft_h_tr,
                    mode="implicit",
                )
                if not conv_g:
                    n_rejected += 1
                    dt = 0.5 * h
                    if dt < cfg.dt_min:
                        overall_ok = False
                        break
                    continue

                # Stage 2: BDF2 from (t_cur, t_g) to t_next = t_cur + h
                t_next = t_cur + h
                biases_next = eval_bias_schedule(bias_schedule, contact_names, t_next)
                c_bdf = (2.0 - gamma) / ((1.0 - gamma) * h)
                w_g = 1.0 / (gamma * (1.0 - gamma) * h)
                w_0 = (1.0 - gamma) / (gamma * h)

                n_h_bdf = w_g * n_g[self.si_nodes] - w_0 * n[self.si_nodes]
                p_h_bdf = w_g * p_g[self.si_nodes] - w_0 * p[self.si_nodes]
                ft_h_bdf = [w_g * ft_g[m] - w_0 * ft[m] for m in range(len(ft))]

                psi_1, n_1, p_1, ft_1, conv_1, nit_1 = self._solve_implicit_stage(
                    biases=biases_next,
                    psi_init=psi_g,
                    n_init=n_g,
                    p_init=p_g,
                    ft_init=ft_g,
                    dt_coeff=c_bdf,
                    n_hist=n_h_bdf,
                    p_hist=p_h_bdf,
                    ft_hist=ft_h_bdf,
                    mode="implicit",
                )
                nit = nit_g + nit_1
                if not conv_1:
                    n_rejected += 1
                    dt = 0.5 * h
                    if dt < cfg.dt_min:
                        overall_ok = False
                        break
                    continue

                # Stage derivatives for LTE & next step's TR stage
                dn_dt_g = c_tr * (n_g[self.si_nodes] - n[self.si_nodes]) - dn_dt_cur
                dp_dt_g = c_tr * (p_g[self.si_nodes] - p[self.si_nodes]) - dp_dt_cur
                dft_dt_g = [c_tr * (ft_g[m] - ft[m]) - dft_dt_cur[m] for m in range(len(ft))]

                dn_dt_1 = c_bdf * n_1[self.si_nodes] - n_h_bdf
                dp_dt_1 = c_bdf * p_1[self.si_nodes] - p_h_bdf
                dft_dt_1 = [c_bdf * ft_1[m] - ft_h_bdf[m] for m in range(len(ft))]

                if cfg.adaptive:
                    c0_l = 1.0 / gamma
                    cg_l = -1.0 / (gamma * (1.0 - gamma))
                    c1_l = 1.0 / (1.0 - gamma)
                    lte_n = k_trbdf2 * h * (c0_l * dn_dt_cur + cg_l * dn_dt_g + c1_l * dn_dt_1)
                    lte_p = k_trbdf2 * h * (c0_l * dp_dt_cur + cg_l * dp_dt_g + c1_l * dp_dt_1)
                    lte_ft = [
                        k_trbdf2 * h * (c0_l * dft_dt_cur[m] + cg_l * dft_dt_g[m] + c1_l * dft_dt_1[m])
                        for m in range(len(ft))
                    ]
                    lte_norm = self._compute_lte_norm(
                        lte_n, lte_p, lte_ft, n_1[self.si_nodes], p_1[self.si_nodes], ft_1
                    )
                else:
                    lte_norm = 0.0

                if cfg.adaptive and lte_norm > 1.0 and h > cfg.dt_min * 1.01:
                    n_rejected += 1
                    factor = max(0.2, min(0.5, 0.85 * (lte_norm ** (-1.0 / 3.0))))
                    dt = max(cfg.dt_min, h * factor)
                    continue

                # Accept TR-BDF2 step
                q_g = self.compute_contact_charges(psi_g)
                q_next = self.compute_contact_charges(psi_1)
                i_cond_next = s._compute_contact_currents(psi_1, n_1, p_1)
                # Exact BDF2 time derivative of contact charge => exact discrete KCL
                i_disp_next = {
                    c: c_bdf * q_next[c] - w_g * q_g[c] + w_0 * q_cur[c]
                    for c in contact_names
                }
                i_tot_next = {c: i_cond_next[c] + i_disp_next[c] for c in contact_names}

                psi, n, p, ft = psi_1, n_1, p_1, ft_1
                q_cur = q_next
                dn_dt_cur, dp_dt_cur, dft_dt_cur = dn_dt_1, dp_dt_1, dft_dt_1
                t_cur = t_next
                step_count += 1

                if cfg.adaptive and not hit_bp:
                    if lte_norm > 1.0e-12:
                        factor = max(0.5, min(2.0, 0.9 * (lte_norm ** (-1.0 / 3.0))))
                    else:
                        factor = 2.0
                    dt = min(cfg.dt_max, max(cfg.dt_min, h * factor))

            # Record accepted step
            t_list.append(t_cur)
            for c in contact_names:
                biases_hist[c].append(biases_next[c])
                i_tot_hist[c].append(i_tot_next[c])
                i_cond_hist[c].append(i_cond_next[c])
                i_disp_hist[c].append(i_disp_next[c])
                q_hist[c].append(q_cur[c])
            dt_hist.append(h)
            lte_hist.append(lte_norm)
            newton_hist.append(nit)
            for m, tr in enumerate(self._compiled_traps):
                active = tr.Nt_si > 0.0
                mean_val = float(np.mean(ft[m][active])) if np.any(active) else 0.0
                trap_mean_hist[tr.spec.name].append(mean_val)

            if cfg.save_snapshots and (step_count % max(1, cfg.snapshot_stride) == 0):
                snapshots.append(
                    TransientSnapshot(
                        t=t_cur,
                        psi=psi.reshape(self.mesh.ny, self.mesh.nx).copy(),
                        n=n.reshape(self.mesh.ny, self.mesh.nx).copy(),
                        p=p.reshape(self.mesh.ny, self.mesh.nx).copy(),
                        ft=[f.copy() for f in ft],
                    )
                )

        # Update underlying solver state to final time point
        s.psi, s.n, s.p = psi.copy(), n.copy(), p.copy()
        self.ft = [f.copy() for f in ft]

        if t_cur < t_end - 1.0e-12 * max(1.0, abs(t_end)):
            overall_ok = False

        return TransientResult(
            t=np.array(t_list, dtype=np.float64),
            biases={c: np.array(v, dtype=np.float64) for c, v in biases_hist.items()},
            currents={c: np.array(v, dtype=np.float64) for c, v in i_tot_hist.items()},
            conduction_currents={c: np.array(v, dtype=np.float64) for c, v in i_cond_hist.items()},
            displacement_currents={c: np.array(v, dtype=np.float64) for c, v in i_disp_hist.items()},
            contact_charges={c: np.array(v, dtype=np.float64) for c, v in q_hist.items()},
            dt_history=np.array(dt_hist, dtype=np.float64),
            lte_history=np.array(lte_hist, dtype=np.float64),
            newton_iters=np.array(newton_hist, dtype=np.int64),
            n_rejected=n_rejected,
            converged=overall_ok,
            method=method,
            snapshots=snapshots,
            trap_mean_occupancy={k: np.array(v, dtype=np.float64) for k, v in trap_mean_hist.items()},
        )
