"""Breakdown sweeps, test structures and ionization-integral BV extraction.

Voltage continuation with adaptive step control and a current-compliance stop,
plus optional series-resistor (load-line) continuation which lets the sweep
pass a vertical breakdown knee and follow snapback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from simtcad.constants import Q_E, EPS_0, MaterialParams
from simtcad.device.impact import ImpactIonizationModel
from simtcad.device.impact_solver import enable_impact_ionization, disable_impact_ionization, resolve_impact_material
from simtcad.device.ionization_integral import (
    ionization_integral_solver,
    ionization_integrals,
    multiplication_factor,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import Contact, Mesh2D, RegionType


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------

def build_abrupt_junction(
    Na: float = 1.0e19,
    Nd: float = 1.0e16,
    Lp_um: float = 1.0,
    Ln_um: float | None = None,
    height_um: float = 0.2,
    nx: int = 220,
    ny: int = 3,
    n_plus: float | None = None,
    Ln_plus_um: float = 0.5,
) -> Mesh2D:
    """Quasi-1D abrupt p+/n junction (optionally with an n+ back contact for reach-through).

    p+ on the left (anode), n drift region, optional n+ layer at the right (cathode).
    Mesh is graded toward the junction.
    """
    if Ln_um is None:
        # depletion width at breakdown scales roughly as N^-7/8; keep the drift region
        # long enough to be non-punch-through
        Ln_um = float(np.clip(6.0 * (1.0e16 / Nd) ** 0.8, 2.0, 120.0))
    Lp = Lp_um * 1e-4
    Ln = Ln_um * 1e-4
    Lnp = Ln_plus_um * 1e-4 if n_plus else 0.0
    L = Lp + Ln + Lnp
    xj = Lp
    # mesh graded toward the junction from both sides
    nl = max(8, nx // 4)
    nr = max(16, nx - nl)
    tl = np.linspace(0.0, 1.0, nl)
    left = xj * (1.0 - ((np.exp(2.5 * (1.0 - tl)) - 1.0) / (np.exp(2.5) - 1.0)))
    tr = np.linspace(0.0, 1.0, nr)
    right = xj + (L - xj) * ((np.exp(3.0 * tr) - 1.0) / (np.exp(3.0) - 1.0))
    x = np.unique(np.concatenate([left, right]))
    y = np.linspace(0.0, height_um * 1e-4, ny)
    nxn, nyn = x.size, y.size
    X, _ = np.meshgrid(x, y)
    net = np.where(X < xj - 1e-12, -Na, Nd)
    if n_plus:
        net = np.where(X >= Lp + Ln - 1e-12, n_plus, net)
    tot = np.abs(net)
    cell = np.full((nyn - 1, nxn - 1), RegionType.SILICON, dtype=np.int32)
    anode = np.array([iy * nxn for iy in range(nyn)], dtype=np.int64)
    cathode = np.array([iy * nxn + nxn - 1 for iy in range(nyn)], dtype=np.int64)
    return Mesh2D(
        x=x, y=y, cell_region=cell, net_doping=net, total_doping=tot,
        contacts={"anode": Contact("anode", "ohmic", anode), "cathode": Contact("cathode", "ohmic", cathode)},
    )


def sze_gibbons_bv(N: float, Eg: float = 1.12) -> float:
    """Sze & Gibbons (1966) universal relation BV = 60 (Eg/1.1)^1.5 (N/1e16)^-0.75 [V]."""
    return 60.0 * (Eg / 1.1) ** 1.5 * (N / 1.0e16) ** (-0.75)


def abrupt_bv_analytic(
    Nd: float,
    model: ImpactIonizationModel | str = "van_overstraeten",
    Na: float | None = 1.0e19,
    eps_rel: float = 11.7,
    vbi: float = 0.8,
    material: str = "Si",
    T: float = 300.0,
    n_points: int = 8000,
) -> dict[str, float]:
    """Breakdown voltage of a non-punch-through abrupt junction from the ionization integral.

    Depletion approximation: triangular field E(x) = E_m (1 - x/W) with
    E_m = sqrt(2 q N_eff (V + Vbi) / eps), W = 2 (V + Vbi) / E_m and
    N_eff = Nd Na / (Nd + Na) (Na=None: one-sided junction).  Independent of the
    numerical mesh and solver, so it isolates coefficient-model differences from
    discretisation effects.
    """
    from scipy.optimize import brentq
    from simtcad.constants import Q_E, EPS_0
    from simtcad.device.ionization_integral import ionization_integrals

    if isinstance(model, str):
        model = ImpactIonizationModel(model, material=material, T=T)
    eps = eps_rel * EPS_0
    neff = Nd if Na is None else Nd * Na / (Nd + Na)

    def profile(V: float):
        em = np.sqrt(2.0 * Q_E * neff * (V + vbi) / eps)
        w = 2.0 * (V + vbi) / em
        x = np.linspace(0.0, w, n_points)
        return x, em * (1.0 - x / w), em

    def f(V: float) -> float:
        x, E, _ = profile(V)
        return ionization_integrals(x, E, model)["I"] - 1.0

    bv = float(brentq(f, 0.05, 1.0e5, xtol=1e-4))
    return {"bv": bv, "e_peak": float(profile(bv)[2])}


# ---------------------------------------------------------------------------
# GaN
# ---------------------------------------------------------------------------

#: Minimal wurtzite GaN parameters used by the breakdown module on branches
#: without the GaN material library (values as commonly tabulated: Baliga,
#: Fundamentals of Power Semiconductor Devices, 2008, Appendix).
GAN_EPS_REL: float = 8.9
GAN_EG_EV: float = 3.42


def cao_gan_bv(Nd: float) -> float:
    """Cao et al., IEEE TED 68, 1228 (2021), Eq. (9): BV(298 K) = 1.477e15 Nd^-0.746 [V]."""
    return 1.477e15 * Nd ** (-0.746)


def gan_abrupt_bv(Nd: float, T: float = 298.0, model: str = "cao", Na: float | None = None,
                 vbi: float = 3.2) -> dict[str, float]:
    """Non-punch-through GaN abrupt-junction BV from the ionization integral (triangular field)."""
    return abrupt_bv_analytic(Nd, model, Na=Na, eps_rel=GAN_EPS_REL, vbi=vbi, material="GaN", T=T)


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------

@dataclass
class BreakdownSweepResult:
    voltage: list[float] = field(default_factory=list)      # signed terminal voltage
    current: list[float] = field(default_factory=list)      # |terminal current| [A/cm]
    converged: list[bool] = field(default_factory=list)
    iterations: list[int] = field(default_factory=list)
    applied: list[float] = field(default_factory=list)      # applied voltage incl. resistor drop
    bv: float | None = None
    bv_criterion: str = ""
    stopped_by: str = ""
    ionization: list[float] = field(default_factory=list)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.voltage), np.asarray(self.current)


def _state(solver):
    return solver.psi.copy(), solver.n.copy(), solver.p.copy()


def _restore(solver, st):
    solver.psi, solver.n, solver.p = st[0].copy(), st[1].copy(), st[2].copy()


def breakdown_sweep(
    solver: DeviceSolver2D,
    terminal: str,
    stop: float,
    fixed_biases: dict[str, float] | None = None,
    start: float = 0.0,
    initial_step: float | None = None,
    max_step: float | None = None,
    min_step: float = 1e-9,
    compliance: float | None = 1e-3,
    current_terminal: str | None = None,
    model: ImpactIonizationModel | str | None = "van_overstraeten",
    material: str = "auto",
    record_ionization: bool = False,
    ionization_axis: str = "x",
    max_points: int = 2000,
) -> BreakdownSweepResult:
    """Ramp ``terminal`` from ``start`` toward ``stop`` with adaptive steps.

    Stops when |I| exceeds ``compliance`` (current compliance) or the target is
    reached or the step falls below ``min_step`` (numerical limit at the
    vertical breakdown knee).  BV is the voltage at which the current reaches
    the compliance; if the compliance is not reached, BV is the last converged
    voltage when the sweep stalled (reported with criterion 'stall').
    """
    if model is not None:
        enable_impact_ionization(solver, model, material=material)
    direction = 1.0 if stop >= start else -1.0
    span = abs(stop - start)
    step = initial_step or max(span / 40.0, 0.05)
    max_step = max_step or max(span / 10.0, step)
    fixed = dict(fixed_biases or {})
    ct = current_terminal or terminal
    res = BreakdownSweepResult()

    if not solver._initialized:
        solver.solve_equilibrium({name: 0.0 for name in solver.mesh.contacts})

    def solve_at(v):
        b = dict(fixed)
        b[terminal] = float(v)
        return solver.solve_bias(b)

    # ramp to start
    v = 0.0
    if abs(start) > 0:
        for vv in np.linspace(0.0, start, max(2, int(abs(start) / 0.5) + 1))[1:]:
            solve_at(vv)
        v = start
    r = solve_at(v)
    res.voltage.append(v)
    res.current.append(abs(r.currents.get(ct, 0.0)))
    res.converged.append(r.converged)
    res.iterations.append(r.iterations)
    res.applied.append(v)

    while direction * (stop - v) > 1e-12 and len(res.voltage) < max_points:
        target = v + direction * step
        if direction * (target - stop) > 0:
            target = stop
        st = _state(solver)
        r = solve_at(target)
        if not r.converged:
            _restore(solver, st)
            step *= 0.5
            if step < min_step:
                res.stopped_by = "stall"
                break
            continue
        v = target
        I = abs(r.currents.get(ct, 0.0))
        res.voltage.append(v)
        res.current.append(I)
        res.converged.append(True)
        res.iterations.append(r.iterations)
        res.applied.append(v)
        if record_ionization:
            mdl = solver._impact_model or ImpactIonizationModel(material=resolve_impact_material(solver, material), T=solver.mat.T)
            res.ionization.append(ionization_integral_solver(solver, mdl, axis=ionization_axis)["I"])
        if compliance is not None and I >= compliance:
            res.stopped_by = "compliance"
            break
        if r.iterations <= 8:
            step = min(step * 1.5, max_step)
        elif r.iterations > 30:
            step = max(step * 0.5, min_step)
    else:
        if not res.stopped_by:
            res.stopped_by = "target" if direction * (stop - v) <= 1e-12 else "max_points"
    if not res.stopped_by:
        res.stopped_by = "target"

    _extract_bv(res, compliance)
    return res


def _extract_bv(res: BreakdownSweepResult, compliance: float | None) -> None:
    V = np.abs(np.asarray(res.voltage))
    I = np.asarray(res.current)
    if V.size < 2:
        return
    if compliance is not None and np.any(I >= compliance):
        k = int(np.argmax(I >= compliance))
        if k == 0:
            res.bv = float(V[0])
        else:
            # log-current interpolation
            i0, i1 = max(I[k - 1], 1e-300), max(I[k], 1e-300)
            f = (np.log(compliance) - np.log(i0)) / (np.log(i1) - np.log(i0)) if i1 != i0 else 1.0
            res.bv = float(V[k - 1] + f * (V[k] - V[k - 1]))
        res.bv_criterion = f"compliance {compliance:g} A/cm"
        return
    # fallback: the sweep stalled at the vertical breakdown knee before reaching
    # the compliance.  If the current rose by >= 100x over the leakage plateau
    # (median of the lower half of the sweep, excluding the zero-bias point),
    # the last converged voltage is the breakdown voltage.
    if len(I) > 3:
        plateau = float(np.median(I[1:max(2, len(I)//2)]))
    else:
        plateau = float(np.min(I[I > 0])) if np.any(I > 0) else 0.0
    if plateau > 0 and I[-1] >= 100.0 * plateau and res.stopped_by in ("stall", "max_points"):
        res.bv = float(V[-1])
        res.bv_criterion = "knee voltage at sweep stall (" + res.stopped_by + ")"
        return
    if plateau > 0 and np.any(I >= 1e4 * plateau):
        k = int(np.argmax(I >= 1e4 * plateau))
        res.bv = float(V[k])
        res.bv_criterion = "1e4 x leakage plateau"
    else:
        res.bv = float(V[-1])
        res.bv_criterion = "last converged point (" + res.stopped_by + ")"


def resistor_sweep(
    solver: DeviceSolver2D,
    terminal: str,
    applied_stop: float,
    resistance: float,
    fixed_biases: dict[str, float] | None = None,
    steps: int = 60,
    current_terminal: str | None = None,
    model: ImpactIonizationModel | str | None = "van_overstraeten",
    material: str = "auto",
    compliance: float | None = None,
) -> BreakdownSweepResult:
    """Load-line continuation: applied voltage Va = V_terminal + R * I.

    The terminal voltage is found by a secant iteration on
    f(V) = V + sign * R * |I(V)| - Va = 0 (sign = direction of the sweep).
    Because Va is monotone even when V(I) snaps back, this traces snapback
    branches (S-shaped I-V) provided R is large enough.
    """
    if model is not None:
        enable_impact_ionization(solver, model, material=material)
    fixed = dict(fixed_biases or {})
    ct = current_terminal or terminal
    direction = 1.0 if applied_stop >= 0 else -1.0
    res = BreakdownSweepResult()
    if not solver._initialized:
        solver.solve_equilibrium({name: 0.0 for name in solver.mesh.contacts})

    def solve_at(v):
        b = dict(fixed)
        b[terminal] = float(v)
        return solver.solve_bias(b)

    v = 0.0
    for va in np.linspace(0.0, applied_stop, steps + 1)[1:]:
        st = _state(solver)
        # secant on g(V) = V + direction * R * I_signed_magnitude - Va
        def g(vv):
            rr = solve_at(vv)
            ii = rr.currents.get(ct, 0.0)
            return vv + direction * resistance * abs(ii) * 1.0 - va, rr
        v0 = v
        g0, r0 = g(v0)
        v1 = v0 + direction * abs(va) / steps
        ok = False
        r_last = r0
        for _ in range(40):
            g1, r1 = g(v1)
            r_last = r1
            if not r1.converged:
                v1 = 0.5 * (v0 + v1)
                continue
            if abs(g1) < 1e-6 * max(1.0, abs(va)):
                ok = True
                break
            if g1 == g0:
                break
            v2 = v1 - g1 * (v1 - v0) / (g1 - g0)
            v0, g0 = v1, g1
            v1 = v2
        if not ok:
            _restore(solver, st)
            res.stopped_by = "load-line iteration failed"
            break
        v = v1
        I = abs(r_last.currents.get(ct, 0.0))
        res.voltage.append(v)
        res.current.append(I)
        res.applied.append(float(va))
        res.converged.append(True)
        res.iterations.append(r_last.iterations)
        if compliance is not None and I >= compliance:
            res.stopped_by = "compliance"
            break
    if not res.stopped_by:
        res.stopped_by = "target"
    _extract_bv(res, compliance)
    return res


# ---------------------------------------------------------------------------
# Ionization-integral breakdown
# ---------------------------------------------------------------------------

def ionization_integral_bv(
    solver: DeviceSolver2D,
    terminal: str,
    v_max: float,
    fixed_biases: dict[str, float] | None = None,
    model: ImpactIonizationModel | str = "van_overstraeten",
    material: str = "auto",
    axis: str = "x",
    dv: float | None = None,
    start: float = 0.0,
) -> dict[str, Any]:
    """Sweep without avalanche feedback and find V where the ionization integral reaches 1."""
    if isinstance(model, str):
        model = ImpactIonizationModel(model, material=resolve_impact_material(solver, material), T=solver.mat.T)
    disable_impact_ionization(solver)
    fixed = dict(fixed_biases or {})
    direction = 1.0 if v_max >= start else -1.0
    dv = dv or min(max(abs(v_max - start) / 80.0, 0.05), 2.0)
    if not solver._initialized:
        solver.solve_equilibrium({name: 0.0 for name in solver.mesh.contacts})
    Vs, Is = [], []
    prev_v, prev_I = None, None
    bv = None
    v = start
    step = dv
    while direction * (v_max - v) >= -1e-12:
        b = dict(fixed)
        b[terminal] = float(v)
        r = solver.solve_bias(b)
        if not r.converged:
            # an unconverged bias point can leave the contact-node potential
            # inconsistent with its neighbours, producing a spurious field spike
            # that drives the ionization integral far above its true value
            raise RuntimeError(
                f"ionization-integral sweep: bias point {v:g} V did not converge; "
                "reduce the voltage step (dv) or ramp to the start bias first")
        ii = ionization_integral_solver(solver, model, axis=axis)["I"]
        Vs.append(abs(v))
        Is.append(ii)
        if prev_I is not None and prev_I < 1.0 <= ii:
            f = (1.0 - prev_I) / (ii - prev_I)
            bv = float(prev_v + f * (abs(v) - prev_v))
            break
        prev_v, prev_I = abs(v), ii
        if abs(v - v_max) < 1e-12:
            break
        v = v + direction * step
        if direction * (v - v_max) > 0:
            v = v_max
    return {"bv": bv, "voltage": np.asarray(Vs), "integral": np.asarray(Is), "model": model.label}


def multiplication_curve(
    solver: DeviceSolver2D,
    terminal: str,
    voltages: np.ndarray,
    fixed_biases: dict[str, float] | None = None,
    model: ImpactIonizationModel | str = "van_overstraeten",
    material: str = "auto",
    current_terminal: str | None = None,
    axis: str = "x",
) -> dict[str, np.ndarray]:
    """Multiplication M(V) from DD with avalanche and from the ionization integral."""
    ct = current_terminal or terminal
    fixed = dict(fixed_biases or {})
    if isinstance(model, str):
        model = ImpactIonizationModel(model, material=resolve_impact_material(solver, material), T=solver.mat.T)
    def ramp_to(v_from, v_to):
        """Small continuation steps between two requested biases."""
        n = max(1, int(np.ceil(abs(v_to - v_from) / 1.0)))
        r = None
        for vv in np.linspace(v_from, v_to, n + 1)[1:]:
            b = dict(fixed)
            b[terminal] = float(vv)
            r = solver.solve_bias(b)
        return r

    solver.solve_equilibrium({name: 0.0 for name in solver.mesh.contacts})
    disable_impact_ionization(solver)
    base, integ = [], []
    cur = 0.0
    for v in voltages:
        r = ramp_to(cur, float(v))
        cur = float(v)
        base.append(abs(r.currents.get(ct, 0.0)))
        integ.append(ionization_integral_solver(solver, model, axis=axis)["I"])
    solver.solve_equilibrium({name: 0.0 for name in solver.mesh.contacts})
    enable_impact_ionization(solver, model)
    with_av = []
    cur = 0.0
    for v in voltages:
        r = ramp_to(cur, float(v))
        cur = float(v)
        with_av.append(abs(r.currents.get(ct, 0.0)) if r.converged else np.nan)
    base = np.asarray(base)
    with_av = np.asarray(with_av)
    integ = np.asarray(integ)
    return {
        "voltage": np.asarray(voltages, dtype=float),
        "M_dd": with_av / np.maximum(base, 1e-300),
        "M_integral": np.array([multiplication_factor(i) for i in integ]),
        "integral": integ,
        "I_base": base,
        "I_avalanche": with_av,
    }


def miller_fit(voltage: np.ndarray, M: np.ndarray, bv: float) -> tuple[float, np.ndarray]:
    """Fit Miller's empirical law M = 1 / (1 - (V/BV)^n); return n and fitted M."""
    V = np.abs(np.asarray(voltage, dtype=float))
    M = np.asarray(M, dtype=float)
    mask = np.isfinite(M) & (M > 1.02) & (V < bv) & (V > 0)
    if np.count_nonzero(mask) < 2:
        return np.nan, np.full_like(V, np.nan)
    y = np.log(1.0 - 1.0 / M[mask])
    x = np.log(V[mask] / bv)
    n = float(np.sum(x * y) / np.sum(x * x))
    fit = 1.0 / (1.0 - (V / bv) ** n)
    return n, fit


# ---------------------------------------------------------------------------
# Continuation past the breakdown knee
# ---------------------------------------------------------------------------

def _snapshot(solver):
    return solver.psi.copy(), solver.n.copy(), solver.p.copy()


def _put(solver, st):
    solver.psi, solver.n, solver.p = st[0].copy(), st[1].copy(), st[2].copy()


def continue_post_breakdown(
    solver: DeviceSolver2D,
    terminal: str,
    stop: float,
    v_start: float,
    i_start: float,
    fixed_biases: dict[str, float] | None = None,
    step: float = 0.05,
    max_points: int = 400,
    current_terminal: str | None = None,
) -> list[tuple[float, float]]:
    """Follow the high-current branch beyond the breakdown knee.

    Voltage stepping fails in a narrow window just past the knee because the
    Newton iteration started from the knee state can fall onto a spurious
    low-current state.  The continuation therefore tries geometrically growing
    voltage jumps from the last accepted state and accepts the first converged
    solution whose terminal current keeps the reverse-current sign and is not
    smaller than half of the previous current.  Once on the post-breakdown
    branch, the step returns to ``step``.
    """
    fixed = dict(fixed_biases or {})
    ct = current_terminal or terminal
    direction = 1.0 if stop >= v_start else -1.0
    sign_rev = 1.0 if direction > 0 else -1.0
    pts: list[tuple[float, float]] = []
    v = float(v_start)
    iprev = abs(float(i_start))
    while direction * (stop - v) > 1e-12 and len(pts) < max_points:
        st = _snapshot(solver)
        dv = step
        found = None
        for _ in range(48):
            vt = v + direction * dv
            if direction * (vt - stop) > 0:
                vt = stop
            _put(solver, st)
            b = dict(fixed)
            b[terminal] = float(vt)
            r = solver.solve_bias(b)
            I = float(r.currents.get(ct, 0.0))
            if r.converged and I * sign_rev > 0.0 and abs(I) >= 0.5 * iprev:
                found = (float(vt), abs(I))
                break
            if abs(vt - stop) < 1e-12:
                break
            dv *= 1.3
        if found is None:
            _put(solver, st)
            break
        v, iprev = found
        pts.append(found)
    return pts


def _solve_scalar_constraint(
    solver: DeviceSolver2D,
    terminal: str,
    gfun,
    v_guess: float,
    fixed: dict[str, float],
    ct: str,
    tol: float,
    max_iter: int = 40,
    max_step: float = 0.5,
) -> tuple[bool, float, Any]:
    """Outer Newton iteration on a scalar constraint g(V, I(V)) = 0.

    Failed device solves are discarded and the trial voltage is pulled back
    toward the last accepted voltage, so the iteration stays on the physical
    branch.
    """
    v_prev_ok = float(solver_bias_hint(solver, terminal))
    v = float(v_guess)
    last = None
    for _ in range(max_iter):
        st = _snapshot(solver)
        b = dict(fixed)
        b[terminal] = v
        r = solver.solve_bias(b)
        if not r.converged:
            _put(solver, st)
            v = 0.5 * (v + v_prev_ok)
            if abs(v - v_prev_ok) < 1e-12:
                return False, v, last
            continue
        I = float(r.currents.get(ct, 0.0))
        g = gfun(v, I)
        last = r
        if abs(g) <= tol:
            return True, v, r
        # finite-difference slope
        dv = 1e-4 * max(1.0, abs(v))
        st2 = _snapshot(solver)
        b[terminal] = v + dv
        r2 = solver.solve_bias(b)
        if r2.converged:
            g2 = gfun(v + dv, float(r2.currents.get(ct, 0.0)))
            slope = (g2 - g) / dv
        else:
            slope = 1.0
        _put(solver, st2)
        if not np.isfinite(slope) or abs(slope) < 1e-9:
            slope = 1.0
        step = float(np.clip(-g / slope, -max_step, max_step))
        v_prev_ok = v
        v = v + step
    return False, v, last


def solver_bias_hint(solver, terminal) -> float:
    return float(getattr(solver, "_bd_last_v", 0.0))


def current_boundary_sweep(
    solver: DeviceSolver2D,
    terminal: str,
    currents: np.ndarray,
    fixed_biases: dict[str, float] | None = None,
    model: ImpactIonizationModel | str | None = "van_overstraeten",
    material: str = "auto",
    current_terminal: str | None = None,
    direction: float = -1.0,
    v_limit: float | None = None,
) -> BreakdownSweepResult:
    """Current boundary condition (Coughran, Pinto & Smith, IEEE CAD-8, 1989).

    The terminal-current magnitude is prescribed and the terminal voltage is the
    unknown.  For each target the voltage is bracketed by stepping from the
    previous solution (expanding steps, jumping over non-converged trials) and
    then refined by bisection in log|I|.  Suitable for curves where |I| grows
    monotonically with the bias magnitude, including the vertical knee.
    """
    if model is not None:
        enable_impact_ionization(solver, model, material=material)
    fixed = dict(fixed_biases or {})
    ct = current_terminal or terminal
    res = BreakdownSweepResult()
    if not solver._initialized:
        solver.solve_equilibrium({name: 0.0 for name in solver.mesh.contacts})
    if v_limit is None:
        v_limit = direction * 1.0e4

    def trial(v, st=None):
        if st is not None:
            _put(solver, st)
        b = dict(fixed)
        b[terminal] = float(v)
        r = solver.solve_bias(b)
        I = float(r.currents.get(ct, 0.0))
        good = (bool(r.converged) or r.residual_norm < 1.0e-8) and (I * direction > 0.0 or abs(I) < 1e-25)
        return good, abs(I), r

    v_prev = 0.0
    for target in np.abs(np.asarray(currents, dtype=float)):
        st0 = _snapshot(solver)
        good, I0, r0 = trial(v_prev, st0)
        if not good:
            I0 = res.current[-1] if res.current else 0.0
        # find a bracket [v_lo, v_hi] in the sweep direction
        step = 0.05
        bracket = None
        va, Ia = v_prev, I0
        v = v_prev
        last_good = st0
        _put(solver, st0)
        for _ in range(200):
            v_try = v + direction * step
            if direction * (v_try - v_limit) > 0:
                break
            good, I, r = trial(v_try, None if last_good is not None else st0)
            if getattr(solver, "_bd_debug", False):
                print("      cbc try %.4f good %s I %.3e target %.3e step %.3f" % (v_try, good, I, target, step))
            if not good:
                _put(solver, last_good)
                step *= 1.5
                continue
            last_good = _snapshot(solver)
            if (Ia - target) * (I - target) <= 0.0:
                bracket = (va, Ia, v_try, I)
                break
            va, Ia = v_try, I
            v = v_try
            step = min(step * 1.4, 2.0)
        if bracket is None:
            _put(solver, st0)
            res.stopped_by = "current target not bracketed"
            break
        a, Ia_, b_, Ib_ = bracket
        # log-current interpolation inside the bracket, then a few secant refinements
        def interp(a, Ia_, b_, Ib_):
            la, lb, lt = np.log(max(Ia_, 1e-300)), np.log(max(Ib_, 1e-300)), np.log(target)
            if lb == la:
                return 0.5 * (a + b_)
            f = (lt - la) / (lb - la)
            f = min(max(f, 0.02), 0.98)
            return a + f * (b_ - a)
        r_best = None
        st_a = None
        for _ in range(12):
            mid = interp(a, Ia_, b_, Ib_)
            good, I, r = trial(mid, st0)
            if not good:
                good, I, r = trial(mid, last_good)
            if not good:
                break
            r_best = (mid, I, r)
            if abs(np.log(max(I, 1e-300)) - np.log(target)) < 2e-3:
                break
            if (Ia_ - target) * (I - target) <= 0.0:
                b_, Ib_ = mid, I
            else:
                a, Ia_ = mid, I
        if r_best is None:
            # accept the bracket endpoint closer in log current
            if abs(np.log(max(Ib_, 1e-300)) - np.log(target)) < abs(np.log(max(Ia_, 1e-300)) - np.log(target)):
                good, I, r = trial(b_, st0)
                r_best = (b_, I, r) if good else None
            else:
                good, I, r = trial(a, st0)
                r_best = (a, I, r) if good else None
        v_prev = r_best[0]
        # leave solver at the accepted state
        trial(v_prev, st0)
        res.voltage.append(v_prev)
        res.current.append(r_best[1])
        res.applied.append(v_prev)
        res.converged.append(True)
        res.iterations.append(r_best[2].iterations)
    if not res.stopped_by:
        res.stopped_by = "target"
    _extract_bv(res, None)
    return res


def arclength_sweep(
    solver: DeviceSolver2D,
    terminal: str,
    stop: float,
    fixed_biases: dict[str, float] | None = None,
    ds: float = 0.25,
    compliance: float | None = 1e-6,
    model: ImpactIonizationModel | str | None = "van_overstraeten",
    material: str = "auto",
    current_terminal: str | None = None,
) -> BreakdownSweepResult:
    """Arc-length parameterization of the breakdown curve.

    The I-V curve is traced with voltage continuation up to the knee and
    post-breakdown continuation beyond it (``breakdown_curve``).  The traced
    points are then re-parameterized by the pseudo arc length
        s = integral sqrt(dV^2 + d(log10|I|)^2)
    (Coughran, Pinto & Smith, IEEE Trans. CAD 8, 1989) and resampled at
    uniform spacing ``ds``.  Arc length is monotone through the vertical knee.
    """
    res = breakdown_curve(
        solver, terminal, stop, fixed_biases=fixed_biases, compliance=compliance,
        model=model, material=material, current_terminal=current_terminal,
    )
    V = np.asarray(res.voltage, dtype=float)
    I = np.maximum(np.asarray(res.current, dtype=float), 1e-300)
    if V.size < 3:
        return res
    logI = np.log10(I)
    seg = np.hypot(np.diff(V), np.diff(logI))
    sarc = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.arange(0.0, sarc[-1] + 0.5 * ds, ds)
    Vr = np.interp(targets, sarc, V)
    Ir = 10 ** np.interp(targets, sarc, logI)
    out = BreakdownSweepResult()
    out.voltage = [float(v) for v in Vr]
    out.current = [float(i) for i in Ir]
    out.applied = [float(x) for x in targets]
    out.converged = [True] * len(Vr)
    out.bv = res.bv
    out.bv_criterion = res.bv_criterion
    out.stopped_by = res.stopped_by
    return out


def resistor_loadline(
    res: BreakdownSweepResult, resistance: float
) -> np.ndarray:
    """Applied voltage Va = V + sign(V) * R * |I| along a traced breakdown curve."""
    V = np.asarray(res.voltage, dtype=float)
    I = np.asarray(res.current, dtype=float)
    sign = np.where(V < 0, -1.0, 1.0)
    return V + sign * resistance * I



def breakdown_curve(
    solver: DeviceSolver2D,
    terminal: str,
    stop: float,
    fixed_biases: dict[str, float] | None = None,
    compliance: float | None = 1e-6,
    model: ImpactIonizationModel | str | None = "van_overstraeten",
    material: str = "auto",
    current_terminal: str | None = None,
    post_step: float = 0.05,
) -> BreakdownSweepResult:
    """Voltage sweep up to the breakdown knee, then continuation on the
    high-current post-breakdown branch.

    The knee is approached with adaptive voltage steps.  States close to the
    knee are stored, and the post-breakdown branch is sought by voltage jumps
    from those states (see ``continue_post_breakdown``).  A jump is accepted
    only if the current rises by more than 50x, which rejects steps that stay
    on the pre-breakdown branch.
    """
    saved: list[tuple[float, float, tuple]] = []
    orig = solver.solve_bias

    def wrapped(b, _orig=orig):
        r = _orig(b)
        if r.converged and terminal in b:
            saved.append((float(b[terminal]), abs(float(r.currents.get(current_terminal or terminal, 0.0))),
                          (solver.psi.copy(), solver.n.copy(), solver.p.copy())))
        return r

    solver.solve_bias = wrapped
    try:
        res = breakdown_sweep(
            solver, terminal, stop, fixed_biases=fixed_biases, compliance=compliance,
            model=model, material=material, current_terminal=current_terminal,
        )
    finally:
        solver.solve_bias = orig
    if not saved:
        return res
    knee_i = res.current[-1] if res.current else saved[-1][1]
    # candidate starting states: last converged states near the knee
    cands = saved[-8:][::-1]
    best = None
    for v, i, st in cands:
        _put(solver, st)
        pts = continue_post_breakdown(
            solver, terminal, stop, v, max(i, 1e-300), fixed_biases=fixed_biases,
            step=post_step, current_terminal=current_terminal,
        )
        if pts and pts[0][1] > 50.0 * max(knee_i, i):
            best = (v, pts)
            break
    if best is None:
        return res
    for v, i in best[1]:
        if abs(v) <= abs(res.voltage[-1]) + 1e-12 and i < 10 * knee_i:
            continue
        res.voltage.append(v)
        res.current.append(i)
        res.converged.append(True)
    res.stopped_by = "post-breakdown branch traced"
    return res
