"""Analytic checks of the lattice heat solver and electrothermal coupling (Phase 4).

References: Wachutka, COMPEL 10, 311 (1990) (lattice heat equation, Joule heat from
quasi-Fermi driving forces); power-law kappa(T) = kappa_300 (T/300)^-alpha [Zheng 2019].
All cases have closed-form solutions (Kirchhoff transform for nonlinear kappa).
"""
from __future__ import annotations

import numpy as np
import pytest

from simtcad.device.thermal import (
    THERMAL_MATERIALS, TBR_GAN_SUBSTRATE, ThermalBC, ThermalGrid, ThermalSolver,
    theta300, theta300_inverse,
)


def _slab(mat="gan", L=10e-4, ny=41, nx=3):
    y = np.linspace(0, L, ny)
    x = np.linspace(0, 1e-4, nx)
    g = ThermalGrid(x, y, np.full((ny - 1, nx - 1), mat, dtype=object), dict(THERMAL_MATERIALS))
    return y, ThermalSolver(g)


@pytest.mark.parametrize("nl", [False, True])
def test_kirchhoff_roundtrip(nl):
    m = THERMAL_MATERIALS["gan"]
    T = np.linspace(250.0, 800.0, 12)
    assert np.allclose(theta300_inverse(m, theta300(m, T)), T, rtol=1e-12)
    ms = THERMAL_MATERIALS["sapphire"]  # alpha = 1 branch
    assert np.allclose(theta300_inverse(ms, theta300(ms, T)), T, rtol=1e-12)


@pytest.mark.parametrize("nl", [False, True])
def test_slab_uniform_generation(nl):
    """Uniform generation H, bottom Dirichlet: kappa dT/dy = H (L - y) -> parabola."""
    L, H = 10e-4, 1e8
    y, s = _slab(L=L)
    P = H * (s.vol_lower + s.vol_upper)
    b, _ = s.boundary_nodes("bottom")
    r = s.solve(P, [ThermalBC(b, "dirichlet", 300.0)], nonlinear=nl)
    T = s.geometric_T(r["T"])[:, 1]
    th = H / 2.0 * (L * y - y ** 2 / 2)
    Ta = 300 + th if not nl else theta300_inverse(THERMAL_MATERIALS["gan"], th)
    assert np.max(np.abs(T - Ta)) / np.max(Ta - 300) < 1e-9


def test_slab_robin_bottom():
    L, H, Rext = 10e-4, 1e8, 1e-7  # m^2 K/W
    y, s = _slab(L=L)
    P = H * (s.vol_lower + s.vol_upper)
    b, lb = s.boundary_nodes("bottom")
    r = s.solve(P, [ThermalBC(b, "robin", 300.0, Rext, lb)], nonlinear=True)
    T = s.geometric_T(r["T"])[:, 1]
    m = THERMAL_MATERIALS["gan"]
    Tb = 300 + H * L * Rext * 1e4
    Ta = theta300_inverse(m, theta300(m, Tb) + H / 2.0 * (L * y - y ** 2 / 2))
    assert abs(T[0] - Tb) < 1e-6
    assert np.max(np.abs(T - Ta)) / np.max(Ta - 300) < 1e-9


def _multilayer(tbr, nl, q=5e4):
    t_gan, t_sub = 2e-4, 100e-4
    yg = np.linspace(0, t_gan, 11)
    ys = -np.linspace(0, t_sub, 60)[::-1][:-1]
    y = np.concatenate([ys, yg])
    x = np.linspace(0, 1e-4, 3)
    ymid = 0.5 * (y[1:] + y[:-1])
    cell = np.empty((y.size - 1, 2), dtype=object)
    cell[ymid < 0] = "sic"
    cell[ymid >= 0] = "gan"
    iy = int(np.argmin(np.abs(y)))
    g = ThermalGrid(x, y, cell, dict(THERMAL_MATERIALS), interfaces=[(iy, tbr)] if tbr else [])
    s = ThermalSolver(g)
    P = np.zeros(s.n_unknowns)
    top, lt = s.boundary_nodes("top")
    P[top] += q * lt
    b, _ = s.boundary_nodes("bottom")
    r = s.solve(P, [ThermalBC(b, "dirichlet", 300.0)], nonlinear=nl)
    mg, ms = THERMAL_MATERIALS["gan"], THERMAL_MATERIALS["sic"]
    if not nl:
        dTa = q * (t_gan / (mg.kappa_300 * 0.01) + t_sub / (ms.kappa_300 * 0.01) + tbr * 1e4)
    else:
        T_sub_top = theta300_inverse(ms, q * t_sub / (ms.kappa_300 * 0.01))
        T_gan_bot = T_sub_top + q * tbr * 1e4
        dTa = theta300_inverse(mg, theta300(mg, T_gan_bot) + q * t_gan / (mg.kappa_300 * 0.01)) - 300
    Ttop = s.geometric_T(r["T"])[-1, 1]
    jump = (r["T"][s.upper[iy * 3 + 1]] - r["T"][iy * 3 + 1]) if tbr else 0.0
    return Ttop - 300, dTa, jump, q * tbr * 1e4


@pytest.mark.parametrize("tbr", [0.0, TBR_GAN_SUBSTRATE])
@pytest.mark.parametrize("nl", [False, True])
def test_multilayer_series_resistance(tbr, nl):
    dT, dTa, jump, jump_a = _multilayer(tbr, nl)
    assert abs(dT - dTa) / dTa < 1e-9
    if tbr:
        assert abs(jump - jump_a) < 1e-6


def test_tbr_adds_expected_resistance():
    d0 = _multilayer(0.0, False)[0]
    d1 = _multilayer(TBR_GAN_SUBSTRATE, False)[0]
    assert abs((d1 - d0) - 5e4 * TBR_GAN_SUBSTRATE * 1e4) < 1e-6


def _spreading_series(mask, xq, W, t, kappa, q_flux, n_terms=3000):
    xs = (np.arange(100001) + 0.5) / 100001 * W
    q = np.where(mask(xs), q_flux, 0.0)
    dxs = W / xs.size
    T = np.full(np.shape(xq), np.sum(q) * dxs / W * t / kappa)
    for mm in range(1, n_terms + 1):
        k = mm * np.pi / W
        qm = 2.0 / W * np.sum(q * np.cos(k * xs)) * dxs
        T += qm / (kappa * k) * np.tanh(k * t) * np.cos(k * xq)
    return T


def test_2d_spreading_fourier_series():
    from simtcad.geom.mesh2d import merge_grid_segments
    W, t, Lg, q = 200e-4, 100e-4, 1e-4, 1e6
    x = merge_grid_segments([np.linspace(0, W / 2 - Lg, 40)[:-1], np.linspace(W / 2 - Lg, W / 2 + Lg, 41),
                             np.linspace(W / 2 + Lg, W, 40)[1:]])
    y = np.cumsum(np.geomspace(4e-4, 0.002e-4, 100))
    y = np.concatenate([[0.0], y / y[-1] * t])
    g = ThermalGrid(x, y, np.full((y.size - 1, x.size - 1), "sic", dtype=object), dict(THERMAL_MATERIALS))
    s = ThermalSolver(g)
    P = np.zeros(s.n_unknowns)
    top, lt = s.boundary_nodes("top")
    xl = x - np.concatenate([[0.0], 0.5 * np.diff(x)])
    xr = x + np.concatenate([0.5 * np.diff(x), [0.0]])
    P[top] += q * np.clip(np.minimum(xr, W / 2 + Lg / 2) - np.maximum(xl, W / 2 - Lg / 2), 0.0, None)
    b, _ = s.boundary_nodes("bottom")
    r = s.solve(P, [ThermalBC(b, "dirichlet", 300.0)], nonlinear=False)
    Ttop = s.geometric_T(r["T"])[-1]
    Ta = _spreading_series(lambda xx: np.abs(xx - W / 2) <= Lg / 2, x, W, t, 3.3, q)
    ic = x.size // 2
    assert abs(Ttop[ic] - Ta[ic]) / (Ta[ic] - 300) < 0.03
    # total heat balance: bottom flux equals injected power
    assert abs(np.sum(P) - q * Lg) / (q * Lg) < 1e-9
