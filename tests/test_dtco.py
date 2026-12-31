"""Unit and integration tests for the SimTCAD DTCO (BSIM4 + ngspice) pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from simtcad.dtco.bsim4 import BSIM4ModelCard, eval_bsim4_iv, fit_bsim4
from simtcad.dtco.circuits import (
    analytic_inverter_vm,
    build_inverter_transient_netlist,
    build_inverter_vtc_netlist,
    build_ring_oscillator_netlist,
    simulate_inverter_transient,
    simulate_inverter_vtc,
    simulate_ring_oscillator,
)
from simtcad.dtco.ngspice import find_ngspice
from simtcad.dtco.tcad_extract import MOSFETDataset
from simtcad.geom.mesh2d import build_mosfet_2d, build_pmos_2d


HAS_NGSPICE = find_ngspice() is not None


def test_build_pmos_2d_polarity() -> None:
    """PMOS preset has n-type substrate and p+ source/drain opposite to NMOS."""
    mn = build_mosfet_2d(L_gate_um=1.0, t_ox_nm=15.0, Na_sub=1e17, Nd_sd=1e19)
    mp = build_pmos_2d(L_gate_um=1.0, t_ox_nm=15.0, Nd_sub=1e17, Na_sd=1e19)
    assert np.allclose(mp.net_doping, -mn.net_doping)
    assert np.allclose(mp.total_doping, mn.total_doping)
    assert set(mp.contacts.keys()) == {"source", "drain", "gate", "bulk"}


def test_explicit_width_scaling() -> None:
    """2D A/cm and F/cm values scale explicitly by W_m * 100 cm/m."""
    id_2d = np.array([0.5, 1.0])  # A/cm
    c_2d = np.array([2.0e-11])    # F/cm
    # W = 10 um = 1e-5 m = 1e-3 cm
    assert np.allclose(MOSFETDataset.current_for_width(id_2d, 10e-6), np.array([5e-4, 1e-3]))
    assert np.allclose(MOSFETDataset.cap_for_width(c_2d, 10e-6), np.array([2e-14]))


def test_netlist_generation_and_validation() -> None:
    """Netlist builders emit valid BSIM4 level=54 SPICE cards and reject even RO stages."""
    nmos = BSIM4ModelCard(name="nch_test", polarity="nmos", vth0=0.6, u0=0.06)
    pmos = BSIM4ModelCard(name="pch_test", polarity="pmos", vth0=-0.6, u0=0.025)

    vtc_net = build_inverter_vtc_netlist(nmos, pmos, vdd=1.8, wn_m=2e-6, wp_m=4e-6, l_m=1e-6)
    assert "level=54" in vtc_net
    assert ".model nch_test nmos" in vtc_net
    assert ".model pch_test pmos" in vtc_net
    assert "dc Vin 0 1.8" in vtc_net

    tran_net = build_inverter_transient_netlist(nmos, pmos, cload_f=10e-15)
    assert "X3 n2 n3 vdd 0 inv" in tran_net
    assert "wrdata inv_tran.dat" in tran_net

    ro_net = build_ring_oscillator_netlist(nmos, pmos, stages=5, cload_f=10e-15)
    assert "X5 n4 n0 vdd 0 inv" in ro_net
    assert ".ic v(n0)=0" in ro_net

    with pytest.raises(ValueError, match="odd"):
        build_ring_oscillator_netlist(nmos, pmos, stages=4)


@pytest.mark.skipif(not HAS_NGSPICE, reason="ngspice executable not installed")
def test_bsim4_fit_pipeline_synthetic_fast() -> None:
    """Fast self-consistency test: generate synthetic BSIM4 I-V data and recover it via fit_bsim4."""
    true_card = BSIM4ModelCard(
        name="nch_true",
        polarity="nmos",
        toxe=1.5e-8,
        ndep=1.0e17,
        vth0=0.58,
        k1=0.80,
        u0=0.062,
        ua=8.0e-10,
        vsat=1.1e5,
        rdsw=100.0,
        nfactor=1.05,
        eta0=0.02,
        pclm=0.8,
    )
    vgs = list(np.linspace(0.0, 1.8, 10))
    vds = list(np.linspace(0.0, 1.8, 10))
    skeleton = MOSFETDataset(
        polarity="nmos",
        L_gate_um=1.0,
        t_ox_nm=15.0,
        N_sub_cm3=1.0e17,
        N_sd_cm3=1.0e19,
        workfunction_shift_V=-0.56,
        id_vg_low_vd={"vd": 0.05, "vg": vgs, "id_A_per_cm": [0.0] * len(vgs)},
        id_vg_high_vd={"vd": 1.8, "vg": vgs, "id_A_per_cm": [0.0] * len(vgs)},
        id_vd_curves=[
            {"vg": 1.2, "vd": vds, "id_A_per_cm": [0.0] * len(vds)},
            {"vg": 1.8, "vd": vds, "id_A_per_cm": [0.0] * len(vds)},
        ],
        cv_curve=None,
    )
    ev = eval_bsim4_iv(true_card, skeleton)
    skeleton.id_vg_low_vd["id_A_per_cm"] = ev.id_vg_low_A_per_cm.tolist()
    skeleton.id_vg_high_vd["id_A_per_cm"] = ev.id_vg_high_A_per_cm.tolist()
    for blk, arr in zip(skeleton.id_vd_curves, ev.id_vd_A_per_cm):
        blk["id_A_per_cm"] = arr.tolist()

    fit = fit_bsim4(skeleton, max_nfev=12, evaluate_cv=False)
    assert fit.rms_rel_id_pct < 2.0
    assert fit.rms_log10_id < 0.15


@pytest.mark.skipif(not HAS_NGSPICE, reason="ngspice executable not installed")
def test_cmos_inverter_and_ring_oscillator_consistency() -> None:
    """Verify inverter VM vs analytic expression and 5-stage RO frequency vs 1/(2*N*t_pd)."""
    nmos = BSIM4ModelCard(
        name="nch_t", polarity="nmos", toxe=1.5e-8, ndep=1e17,
        vth0=0.45, k1=1.0, u0=0.075, ua=1e-9, vsat=1.2e5, rdsw=10.0, nfactor=1.0, eta0=0.01, pclm=0.3,
    )
    pmos = BSIM4ModelCard(
        name="pch_t", polarity="pmos", toxe=1.5e-8, ndep=1e17,
        vth0=-0.46, k1=0.95, u0=0.028, ua=1e-10, vsat=1.4e5, rdsw=10.0, nfactor=1.0, eta0=0.01, pclm=0.3,
    )
    vtc = simulate_inverter_vtc(nmos, pmos, vdd=1.8, wn_m=2e-6, wp_m=4e-6, l_m=1e-6)
    avm = analytic_inverter_vm(vtc, nmos, pmos)
    assert 0.7 < vtc.vm < 1.1
    assert avm.err_square_law_pct < 5.0
    assert avm.err_vel_sat_pct < 5.0

    tran = simulate_inverter_transient(nmos, pmos, vdd=1.8, wn_m=2e-6, wp_m=4e-6, l_m=1e-6, cload_f=10e-15)
    ro = simulate_ring_oscillator(
        nmos, pmos, stages=5, vdd=1.8, wn_m=2e-6, wp_m=4e-6, l_m=1e-6, cload_f=10e-15, t_pd_inv_s=tran.t_pd_s,
    )
    assert ro.freq_hz > 1e6
    assert ro.freq_err_pct is not None and ro.freq_err_pct < 2.0
