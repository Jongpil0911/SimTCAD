"""Tests for DOE, Response Surface Modeling, Sobol Sensitivity, and Pareto Front (simtcad.doe)."""

from __future__ import annotations

import numpy as np
import pytest

from simtcad.doe import (
    ParamSpec,
    QuadraticRSM,
    central_composite,
    full_factorial,
    latin_hypercube,
    pareto_front,
    sobol_samples,
    sobol_sensitivity,
)


def test_samplers_bounds_and_stratification() -> None:
    bounds = [
        ParamSpec("L_gate", 0.1, 1.0),
        ParamSpec("Na", 1e16, 1e18, log_scale=True),
    ]
    names, X_ff = full_factorial(bounds, levels=[3, 4])
    assert names == ["L_gate", "Na"]
    assert X_ff.shape == (12, 2)

    _, X_lhs = latin_hypercube(bounds, n_samples=20, seed=7)
    assert X_lhs.shape == (20, 2)
    assert np.all((X_lhs[:, 0] >= 0.1) & (X_lhs[:, 0] <= 1.0))
    assert np.all((X_lhs[:, 1] >= 1e16) & (X_lhs[:, 1] <= 1e18))
    # Verify exact 1D stratification in first column (one sample per 1/20 bin)
    bins = np.floor((X_lhs[:, 0] - 0.1) / (0.9 / 20)).astype(int)
    bins = np.clip(bins, 0, 19)
    assert len(set(bins.tolist())) == 20

    _, X_ccd = central_composite(bounds, face_centered=True)
    assert X_ccd.shape == (4 + 4 + 1, 2)

    _, X_sob = sobol_samples(bounds, n_samples=16, seed=3)
    assert X_sob.shape == (16, 2)


def test_quadratic_rsm_exact_on_polynomial() -> None:
    bounds = {"x1": (0.0, 2.0), "x2": (-1.0, 3.0), "x3": (1.0, 5.0)}
    _, X = central_composite(bounds, face_centered=True)

    def poly(M: np.ndarray) -> np.ndarray:
        x1, x2, x3 = M[:, 0], M[:, 1], M[:, 2]
        return 2.5 + 1.3 * x1 - 0.7 * x2 + 0.4 * x3 + 0.9 * x1 * x2 - 0.5 * x1**2 + 0.2 * x3**2

    y = poly(X)
    rsm = QuadraticRSM(bounds).fit(X, y)
    assert rsm.r2_ == pytest.approx(1.0, abs=1e-12)
    assert rsm.rmse_ < 1e-11
    _, X_test = latin_hypercube(bounds, n_samples=30, seed=99)
    assert np.allclose(rsm.predict(X_test), poly(X_test), atol=1e-10)


def test_sobol_sensitivity_ishigami_analytic() -> None:
    """Validate Saltelli/Jansen estimator against exact analytic Ishigami function (a=7, b=0.1)."""
    a, b = 7.0, 0.1
    bounds = {"x1": (-np.pi, np.pi), "x2": (-np.pi, np.pi), "x3": (-np.pi, np.pi)}

    def ishigami(X: np.ndarray) -> np.ndarray:
        return np.sin(X[:, 0]) + a * (np.sin(X[:, 1]) ** 2) + b * (X[:, 2] ** 4) * np.sin(X[:, 0])

    # Exact analytic Sobol indices for Ishigami (a=7, b=0.1)
    V1 = 0.5 * (1.0 + b * (np.pi ** 4) / 5.0) ** 2
    V2 = (a ** 2) / 8.0
    V13 = (b ** 2) * (np.pi ** 8) * (1.0 / 18.0 - 1.0 / 50.0)
    Vtot = V1 + V2 + V13
    S1_ref = V1 / Vtot
    S2_ref = V2 / Vtot
    ST3_ref = V13 / Vtot

    res = sobol_sensitivity(ishigami, bounds, n_base=2048, seed=123)
    assert res.S1["x1"] == pytest.approx(S1_ref, abs=0.03)
    assert res.S1["x2"] == pytest.approx(S2_ref, abs=0.03)
    assert abs(res.S1["x3"]) < 0.03
    assert res.ST["x3"] == pytest.approx(ST3_ref, abs=0.03)


def test_pareto_front_power_device_tradeoff() -> None:
    # Minimize Ron_sp, maximize BV
    objs = np.array([
        [1.0, 600.0],   # Pareto
        [2.0, 1200.0],  # Pareto
        [3.0, 1100.0],  # Dominated by [2.0, 1200.0]
        [1.5, 500.0],   # Dominated by [1.0, 600.0]
        [4.0, 1700.0],  # Pareto
    ])
    idx = pareto_front(objs, minimize=[True, False])
    assert idx.tolist() == [0, 1, 4]
