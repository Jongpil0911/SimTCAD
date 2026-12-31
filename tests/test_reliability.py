"""Tests for Device Reliability Models: NBTI, HCI, and TDDB (simtcad.device.reliability)."""

from __future__ import annotations

import numpy as np
import pytest

from simtcad.device.reliability import (
    HCIParams,
    NBTIParams,
    TDDBParams,
    hci_gate_current,
    hci_lifetime,
    hci_substrate_current,
    nbti_delta_vth,
    nbti_lifetime,
    nbti_rd_pde_1d,
    nbti_recovery,
    tddb_lifetime_e_model,
    tddb_lifetime_inv_e_model,
    tddb_weibull_cdf,
)


def test_nbti_power_law_and_lifetime_roundtrip() -> None:
    p = NBTIParams(species="H2")
    assert p.time_exponent == pytest.approx(1.0 / 6.0)
    t = np.array([1.0, 1e6])
    dv = nbti_delta_vth(t, E_ox_MV_cm=6.0, T_K=398.15, params=p)
    # 6 decades in time -> 1 decade in Delta Vth for n = 1/6
    assert dv[1] / dv[0] == pytest.approx(10.0, rel=1e-9)

    tau = nbti_lifetime(0.05, E_ox_MV_cm=6.0, T_K=398.15, params=p)
    assert float(nbti_delta_vth(tau, E_ox_MV_cm=6.0, T_K=398.15, params=p)) == pytest.approx(0.05, rel=1e-9)

    rec = nbti_recovery(0.05, t_stress_s=1000.0, t_relax_s=np.array([0.0, 1000.0]), params=p)
    assert rec[0] == pytest.approx(0.05)
    assert rec[1] < rec[0]


def test_nbti_1d_rd_pde_t_quarter_slope() -> None:
    """1D Reaction-Diffusion PDE in diffusion-limited regime must exhibit slope ~ 0.25 (t^(1/4))."""
    t = np.logspace(0, 4, 25)
    nit = nbti_rd_pde_1d(t, kf_N0=1.0e14, kr=1.0e-12, D_H=1.0e-14, L_ox_cm=1.0e-4, n_x=80)
    # Log-log slope over [10^2, 10^4] s
    mask = t >= 100.0
    slope, _ = np.polyfit(np.log10(t[mask]), np.log10(nit[mask]), 1)
    assert slope == pytest.approx(0.25, abs=0.03)


def test_hci_lucky_electron_scaling() -> None:
    p = HCIParams()
    assert p.m_exponent == pytest.approx(3.7 / 1.3, rel=1e-6)
    Em = np.array([1.5e5, 2.0e5, 2.5e5])
    Id = np.full_like(Em, 1.0e-3)
    Isub = hci_substrate_current(Id, Em, p)
    Ig = hci_gate_current(Id, Em, params=p)
    # Higher peak field -> exponentially higher Isub and Ig, and Isub > Ig since phi_i < phi_b
    assert np.all(np.diff(Isub) > 0)
    assert np.all(Isub > Ig)
    tau = hci_lifetime(Id, Isub, W_cm=1.0e-4, params=p)
    # Log-log slope of (tau * Id / W) vs (Isub / Id) must equal -m exactly
    slope, _ = np.polyfit(np.log10(Isub / Id), np.log10(tau * Id / 1.0e-4), 1)
    assert slope == pytest.approx(-p.m_exponent, rel=1e-9)


def test_tddb_e_and_inv_e_and_weibull_area_scaling() -> None:
    p = TDDBParams(beta=1.5, A_ref_cm2=1.0e-4)
    E = np.array([6.0, 8.0, 10.0])
    t_e = tddb_lifetime_e_model(E, T_K=300.0, params=p)
    t_ie = tddb_lifetime_inv_e_model(E, params=p)
    assert np.all(np.diff(t_e) < 0)
    assert np.all(np.diff(t_ie) < 0)
    # Higher temperature reduces E-model lifetime
    assert float(tddb_lifetime_e_model(8.0, T_K=400.0, params=p)) < float(tddb_lifetime_e_model(8.0, T_K=300.0, params=p))

    # Weibull area scaling: 10x larger area shifts t63 by 10^(-1/beta)
    t63_ref = 1.0e7
    t63_big = t63_ref * (0.1 ** (1.0 / p.beta))
    f_at_t63 = float(tddb_weibull_cdf(t63_big, t63_ref, area_cm2=10.0 * p.A_ref_cm2, params=p))
    assert f_at_t63 == pytest.approx(1.0 - np.exp(-1.0), rel=1e-9)
