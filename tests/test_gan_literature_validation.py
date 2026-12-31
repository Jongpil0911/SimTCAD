"""Fast regression tests for published-literature 2D AlGaN/GaN HEMT validation.

All tests enforce polarization_scale = 1.0 (no physics-knob tuning) and verify
the matched literature benchmarks on fast meshes so pytest stays quick (<20 s).
"""

from __future__ import annotations

import warnings

import numpy as np

from simtcad.constants import Q_E
from simtcad.device.analytic import extract_hemt_metrics
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d, build_gan_hemt_pgate_2d


def test_lit_im2020_dmode_low_vd_transfer() -> None:
    """Im et al., Crystals 10(9), 848 (2020): Vd=0.1 V D-mode transfer matches Vth and Id(0 V)."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    m = build_gan_hemt_dmode_2d(
        L_g_um=5.0, L_sg_um=4.0, L_gd_um=4.0, L_ohmic_um=0.5,
        al_fraction=0.25, t_bar_nm=25.0, H_ch_nm=150.0, H_buf_nm=1000.0,
        N_trap_buf=1.0e17, mu_2deg=1420.0, gate_workfunction_eV=5.15,
        polarization_scale=1.0,
        nx_ohmic=3, nx_sg=6, nx_g=10, nx_gd=6, ny_buf=6, ny_ch=16, ny_bar=8,
    )
    s = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg", enable_srh=True, max_newton_iter=50))
    assert s.solve_equilibrium().converged
    s.solve_bias({"drain": 0.1})
    vgs = np.linspace(0.0, -6.5, 14)
    res = s.sweep_bias("gate", vgs, fixed_biases={"drain": 0.1})
    assert all(r.converged for r in res)
    ids = np.array([r.currents["drain"] for r in res])
    met = extract_hemt_metrics(vgs, ids, Vd=0.1, W_cm=m.width)
    id_0v_mA_mm = float(ids[0] * 100.0)
    assert -5.8 <= met.vth_const_curr <= -4.5, f"Vth={met.vth_const_curr}"
    assert 10.2 <= id_0v_mA_mm <= 14.2, f"Id(0V)={id_0v_mA_mm}"


def test_lit_chakraborty2022_2deg_and_cv_plateau() -> None:
    """Chakraborty et al., Micromachines 13(1), 84 (2022): Hall ns=9.0e12 and C_max=275 nF/cm^2."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    m = build_gan_hemt_dmode_2d(
        L_g_um=10.0, L_sg_um=2.0, L_gd_um=2.0, L_ohmic_um=0.5,
        al_fraction=0.21, t_bar_nm=28.5, H_ch_nm=50.0, H_buf_nm=200.0,
        N_trap_buf=1.0e17, mu_2deg=1300.0, gate_workfunction_eV=5.15,
        polarization_scale=1.0,
        nx_ohmic=3, nx_sg=6, nx_g=10, nx_gd=6, ny_buf=6, ny_ch=16, ny_bar=8,
    )
    s = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg", enable_srh=True, max_newton_iter=50))
    r_eq = s.solve_equilibrium()
    assert r_eq.converged
    x_g = (0.5 + 2.0 + 5.0) * 1e-4
    ns_eq = float(r_eq.sheet_electron_density(x_pos_cm=x_g))
    assert abs(ns_eq - 9.0e12) / 9.0e12 <= 0.10, f"ns_eq={ns_eq:.3e}"
    s.solve_bias({"drain": 0.05})
    res = s.sweep_bias("gate", np.array([0.0, -0.5]), fixed_biases={"drain": 0.05})
    assert all(r.converged for r in res)
    ns0 = float(res[0].sheet_electron_density(x_pos_cm=x_g))
    ns1 = float(res[1].sheet_electron_density(x_pos_cm=x_g))
    c_plateau = Q_E * (ns0 - ns1) / 0.5 * 1e9
    assert abs(c_plateau - 275.0) / 275.0 <= 0.05, f"C_max={c_plateau:.1f}"


def test_lit_emode_ohmic_pgan_vth() -> None:
    """Ohmic-gate E-mode p-GaN HEMT (x=0.15, d=15 nm): matches Greco (2018) 1D analytic expression."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    m = build_gan_hemt_pgate_2d(
        L_g_um=2.0, L_sg_um=1.0, L_gd_um=4.0, L_ohmic_um=0.4,
        al_fraction=0.15, t_bar_nm=15.0, t_pgan_nm=110.0, Na_pgan=2.0e19,
        H_ch_nm=150.0, H_buf_nm=800.0, N_trap_buf=1.0e17, gate_kind="ohmic",
        polarization_scale=1.0,
        nx_ohmic=3, nx_sg=6, nx_g=10, nx_gd=6, ny_buf=6, ny_ch=16, ny_bar=8, ny_pgan=8,
    )
    s = DeviceSolver2D(m, config=SolverConfig(mobility_model="gan_2deg", enable_srh=True, max_newton_iter=50))
    assert s.solve_equilibrium().converged
    s.solve_bias({"drain": 0.1})
    vgs = np.linspace(0.0, 2.5, 11)
    res = s.sweep_bias("gate", vgs, fixed_biases={"drain": 0.1})
    assert all(r.converged for r in res)
    ids = np.array([r.currents["drain"] for r in res])
    met = extract_hemt_metrics(vgs, ids, Vd=0.1, W_cm=m.width)
    assert 0.70 <= met.vth_max_gm <= 1.25, f"Vth_gm={met.vth_max_gm}"
    assert 0.80 <= met.vth_const_curr <= 1.30, f"Vth_1mA={met.vth_const_curr}"
