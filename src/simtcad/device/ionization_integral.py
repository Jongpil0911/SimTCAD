"""Ionization-integral post-processing for avalanche breakdown.

Along a path through the depletion region the avalanche breakdown condition is

    I_n = int_0^W alpha_n exp( -int_0^x (alpha_n - alpha_p) dx' ) dx = 1

for electron-initiated multiplication, and the analogous hole integral

    I_p = int_0^W alpha_p exp( -int_x^W (alpha_p - alpha_n) dx' ) dx = 1.

The electron multiplication is M_n = 1 / (1 - I_n) while I_n < 1
(W. Shockley formulation; see S. M. Sze and K. K. Ng, Physics of
Semiconductor Devices, 3rd ed., Wiley 2007, ch. 2).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from simtcad.device.impact import ImpactIonizationModel


def _cumtrapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(y, dtype=np.float64)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def ionization_integrals(
    x: np.ndarray, E: np.ndarray, model: ImpactIonizationModel
) -> dict[str, float]:
    """Electron/hole ionization integrals along a 1D path (x ascending, E signed or not)."""
    x = np.asarray(x, dtype=np.float64)
    Ea = np.abs(np.asarray(E, dtype=np.float64))
    an, ap, _, _ = model.coefficients(Ea, Ea)
    # restrict to the high-field (depletion) portion where alpha is meaningful
    diff = an - ap
    cum = _cumtrapz(diff, x)
    # electron-initiated integral, electrons enter at x = 0:
    #   I_n = int an(x) exp(-int_0^x (an - ap) dx') dx
    with np.errstate(over="ignore", invalid="ignore"):
        log_n = np.clip(-cum, -700.0, 700.0)
        I_n = float(np.trapezoid(an * np.exp(log_n), x))
    # hole-initiated integral, holes enter at x = W:
    #   I_p = int ap(x) exp(-int_x^W (ap - an) dx') dx
    total = cum[-1]
    with np.errstate(over="ignore", invalid="ignore"):
        log_p = np.clip(total - cum, -700.0, 700.0)
        I_p = float(np.trapezoid(ap * np.exp(log_p), x))
    if not np.isfinite(I_n):
        I_n = np.inf
    if not np.isfinite(I_p):
        I_p = np.inf
    return {"I_n": I_n, "I_p": abs(I_p), "I": max(I_n, abs(I_p))}


def multiplication_factor(I: float) -> float:
    if I >= 1.0:
        return np.inf
    return 1.0 / (1.0 - I)


def edge_electric_field(solver) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return node-centered (Ex, Ey) on the mesh from the current potential."""
    m = solver.mesh
    psi = np.asarray(solver.psi, dtype=np.float64).reshape(m.ny, m.nx)
    dpsi_dy, dpsi_dx = np.gradient(psi, m.y, m.x)
    return m.x, m.y, -dpsi_dx, -dpsi_dy


def line_field_profile(solver, axis: str = "x", index: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Field magnitude along a mesh line parallel to x (axis='x') or y."""
    x, y, Ex, Ey = edge_electric_field(solver)
    Emag = np.hypot(Ex, Ey)
    if axis == "x":
        iy = solver.mesh.ny // 2 if index is None else index
        return x.copy(), Emag[iy, :].copy()
    ix = solver.mesh.nx // 2 if index is None else index
    return y.copy(), Emag[:, ix].copy()


def ionization_integral_solver(solver, model: ImpactIonizationModel, axis: str = "x", index: int | None = None) -> dict[str, float]:
    s, E = line_field_profile(solver, axis=axis, index=index)
    return ionization_integrals(s, E, model)


def trace_field_line(
    solver, x0: float, y0: float, ds: float | None = None, max_steps: int = 20000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace the electric-field line through (x0, y0) in both directions.

    Returns (s, E_along, points) with s the arc coordinate.  Bilinear
    interpolation of the nodal field components on the tensor mesh.
    """
    from scipy.interpolate import RegularGridInterpolator

    m = solver.mesh
    x, y, Ex, Ey = edge_electric_field(solver)
    fx = RegularGridInterpolator((y, x), Ex, bounds_error=False, fill_value=0.0)
    fy = RegularGridInterpolator((y, x), Ey, bounds_error=False, fill_value=0.0)
    if ds is None:
        ds = 0.2 * min(np.min(np.diff(x)), np.min(np.diff(y)))

    def field(px, py):
        ex = float(fx([[py, px]])[0])
        ey = float(fy([[py, px]])[0])
        return ex, ey

    def march(sign):
        pts = []
        px, py = x0, y0
        for _ in range(max_steps):
            ex, ey = field(px, py)
            em = np.hypot(ex, ey)
            if em <= 0.0:
                break
            # RK2
            hx, hy = sign * ex / em, sign * ey / em
            mx, my = px + 0.5 * ds * hx, py + 0.5 * ds * hy
            ex2, ey2 = field(mx, my)
            em2 = np.hypot(ex2, ey2)
            if em2 <= 0.0:
                break
            px += ds * sign * ex2 / em2
            py += ds * sign * ey2 / em2
            if px < x[0] or px > x[-1] or py < y[0] or py > y[-1]:
                break
            pts.append((px, py, em2))
        return pts

    back = march(-1.0)[::-1]
    fwd = march(+1.0)
    pts = back + [(x0, y0, np.hypot(*field(x0, y0)))] + fwd
    arr = np.array(pts)
    s = np.arange(arr.shape[0]) * ds
    return s, arr[:, 2], arr[:, :2]


def ionization_integral_field_lines(
    solver, model: ImpactIonizationModel, seeds: list[tuple[float, float]] | None = None, n_seeds: int = 9
) -> dict:
    """Maximum ionization integral over field lines seeded at the highest-field nodes."""
    m = solver.mesh
    x, y, Ex, Ey = edge_electric_field(solver)
    Emag = np.hypot(Ex, Ey)
    semi = solver.is_si.reshape(m.ny, m.nx)
    Em = np.where(semi, Emag, 0.0)
    if seeds is None:
        flat = np.argsort(Em.ravel())[::-1]
        seeds = []
        for f in flat:
            iy, ix = divmod(int(f), m.nx)
            px, py = float(x[ix]), float(y[iy])
            if all((px - sx) ** 2 + (py - sy) ** 2 > (0.02 * (x[-1] - x[0])) ** 2 for sx, sy in seeds):
                seeds.append((px, py))
            if len(seeds) >= n_seeds:
                break
    best = {"I": 0.0}
    results = []
    for sx, sy in seeds:
        s, E, pts = trace_field_line(solver, sx, sy)
        if s.size < 3:
            continue
        r = ionization_integrals(s, E, model)
        r["seed"] = (sx, sy)
        results.append(r)
        if r["I"] > best["I"]:
            best = r
    best["lines"] = results
    return best
