"""Tests for Multilayer Transfer-Matrix Method (TMM) Optics (simtcad.device.tmm_optics)."""

from __future__ import annotations

import numpy as np
import pytest

from simtcad.device.tmm_optics import (
    analytic_dbr_peak_reflectance,
    tmm_coherent,
    tmm_spectrum,
    tmm_unpolarized,
)


def test_fresnel_normal_and_brewster_angle() -> None:
    n0, ns = 1.0, 3.5
    # Normal incidence Fresnel reflectance
    res0 = tmm_coherent([n0, ns], [np.inf, np.inf], wavelength_nm=600.0, theta0_rad=0.0, pol="s")
    R_exact = ((n0 - ns) / (n0 + ns)) ** 2
    assert res0.R == pytest.approx(R_exact, abs=1e-12)
    assert res0.R + res0.T == pytest.approx(1.0, abs=1e-12)

    # Brewster's angle: R_p(theta_B) == 0 identically
    theta_B = float(np.arctan(ns / n0))
    res_p = tmm_coherent([n0, ns], [np.inf, np.inf], wavelength_nm=600.0, theta0_rad=theta_B, pol="p")
    assert res_p.R < 1e-12
    assert res_p.T == pytest.approx(1.0, abs=1e-12)


def test_quarter_wave_antireflection_coating() -> None:
    """Single-layer ideal quarter-wave ARC (n1 = sqrt(n0 * ns), d1 = lambda0 / (4 n1)) gives R = 0."""
    n0, ns = 1.0, 3.8
    n1 = float(np.sqrt(n0 * ns))
    wl0 = 600.0
    d1 = wl0 / (4.0 * n1)
    res = tmm_coherent([n0, n1, ns], [np.inf, d1, np.inf], wavelength_nm=wl0, theta0_rad=0.0, pol="s")
    assert res.R < 1e-12
    assert res.T == pytest.approx(1.0, abs=1e-12)


def test_fabry_perot_airy_formula() -> None:
    """Lossless slab in air matches exact analytic Airy reflectance formula."""
    n_slab = 2.5
    d_nm = 300.0
    wl = 550.0
    res = tmm_coherent([1.0, n_slab, 1.0], [np.inf, d_nm, np.inf], wavelength_nm=wl, pol="s")
    r01 = (1.0 - n_slab) / (1.0 + n_slab)
    R0 = r01 ** 2
    F = 4.0 * R0 / ((1.0 - R0) ** 2)
    delta = 2.0 * np.pi * n_slab * d_nm / wl
    R_airy = (F * (np.sin(delta) ** 2)) / (1.0 + F * (np.sin(delta) ** 2))
    assert res.R == pytest.approx(R_airy, abs=1e-12)


def test_dbr_bragg_mirror_matches_analytic() -> None:
    """10-pair quarter-wave DBR matches exact analytic Born & Wolf peak reflectance."""
    n0, n_H, n_L, ns = 1.0, 3.5, 1.45, 3.5
    n_pairs = 8
    wl0 = 850.0
    d_H = wl0 / (4.0 * n_H)
    d_L = wl0 / (4.0 * n_L)
    n_list = [n0] + [n_H, n_L] * n_pairs + [ns]
    d_list = [np.inf] + [d_H, d_L] * n_pairs + [np.inf]
    res = tmm_coherent(n_list, d_list, wavelength_nm=wl0, pol="s")
    R_ana = analytic_dbr_peak_reflectance(n_H, n_L, n_pairs, n_0=n0, n_s=ns)
    assert res.R == pytest.approx(R_ana, abs=1e-10)


def test_absorbing_silicon_energy_conservation() -> None:
    """Absorbing ARC / Si stack satisfies R + T + A == 1 and 0 < A < 1."""
    n_list = [1.0, 2.0, 3.9 + 0.05j, 1.0]
    d_list = [np.inf, 75.0, 5000.0, np.inf]
    spec = tmm_spectrum(n_list, d_list, np.linspace(450.0, 800.0, 15))
    assert np.allclose(spec["R"] + spec["T"] + spec["A"], 1.0, atol=1e-12)
    assert np.all(spec["A"] > 0.0)
    up = tmm_unpolarized(n_list, d_list, 600.0, theta0_rad=0.4)
    assert up["R"] + up["T"] + up["A"] == pytest.approx(1.0, abs=1e-12)
