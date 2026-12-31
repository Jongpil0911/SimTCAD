"""Solar-cell and LED model tests (optics, TMM, illuminated IV, EQE, ABC)."""
import numpy as np
import pytest

from simtcad.device import led, optics
from simtcad.device.solar import (
    SolarCellSimulator, SolarCellStack, extract_solar_metrics, ideal_diode_voc,
    sq_detailed_balance_jsc,
)


def test_optical_data_and_spectrum():
    wl, n, k = optics.load_nk("Si")
    assert wl[0] == pytest.approx(250.0) and wl[-1] >= 1400.0
    assert optics.load_nk("GaAs")[0].size > 20
    # Green 2008: alpha(800 nm) ~ 850 cm^-1, alpha(1000 nm) ~ 64 cm^-1
    assert optics.absorption_coefficient("Si", 800.0) == pytest.approx(850.0, rel=0.05)
    assert optics.absorption_coefficient("Si", 1000.0) == pytest.approx(64.0, rel=0.05)
    assert optics.absorption_coefficient("GaAs", 600.0) > optics.absorption_coefficient("Si", 600.0)
    assert optics.spectrum_power_density() == pytest.approx(1000.0, rel=0.01)


def test_tmm_bare_and_quarter_wave_arc():
    ns = 3.5
    R, T, A = optics.tmm_normal(600.0, [], 1.0, ns)
    assert R == pytest.approx(optics.bare_reflectance(ns), abs=1e-12)
    assert R + T == pytest.approx(1.0, abs=1e-12)
    for ns in (1.5, 2.4, 3.5, 4.0):
        n1 = np.sqrt(ns)
        lam = 600.0
        R, T, _ = optics.tmm_normal(lam, [(n1, lam / (4 * n1))], 1.0, ns)
        assert R == pytest.approx(optics.quarter_wave_arc_reflectance(n1, ns), abs=1e-10)
    # ideal ARC on Si near 600 nm: quarter wave of Si3N4 (n ~ 2.0) reduces reflection
    ns_si = optics.refractive_index("Si", 600.0).real
    n1 = np.sqrt(ns_si)
    R_arc = optics.tmm_normal(600.0, [(n1, 600.0 / (4 * n1))], 1.0, ns_si)[0]
    assert R_arc < 0.01 < optics.bare_reflectance(ns_si)
    # half-wave layer is absent: R equals bare substrate
    R_half = optics.tmm_normal(600.0, [(n1, 600.0 / (2 * n1))], 1.0, ns_si)[0]
    assert R_half == pytest.approx(optics.bare_reflectance(ns_si), abs=1e-10)


def test_beer_lambert_generation_integral_matches_absorbed_flux():
    x = np.unique(np.concatenate([np.geomspace(1e-9, 200e-4, 3000), [0.0]]))  # resolve UV absorption depth
    prof = optics.beer_lambert_generation(x, "Si", reflectance=0.0, thickness_cm=200e-4)
    g_int = np.trapezoid(prof.generation, x)
    absorbed = np.trapezoid(prof.absorbed_photon_flux, prof.wavelengths_nm)
    assert g_int == pytest.approx(absorbed, rel=0.02)
    assert np.all(np.diff(prof.generation[:50]) < 0)  # decays from the front
    prof2 = optics.beer_lambert_generation(x, "Si", reflectance=0.0, thickness_cm=200e-4, rear_reflectance=0.9)
    assert optics.photocurrent_density_max(prof2) > optics.photocurrent_density_max(prof)
    jmax = optics.photocurrent_density_max(prof) * 1e3
    assert 30.0 < jmax < 44.0


def test_metric_extraction_and_ideal_voc():
    vt = 0.025852
    j0, jsc = 1e-12, 0.035
    V = np.linspace(0, 0.75, 400)
    J = jsc - j0 * np.expm1(V / vt)
    m = extract_solar_metrics(V, J)
    assert m["jsc"] == pytest.approx(jsc, rel=1e-6)
    assert m["voc"] == pytest.approx(ideal_diode_voc(jsc, j0, vt=vt), abs=1e-4)
    assert 0.8 < m["ff"] < 0.9
    assert 30 < sq_detailed_balance_jsc(1.12) * 1e3 < 46


def _sim():
    st = SolarCellStack(layers=[(0.5, 1e19), (199.5, -1e16)])
    sim = SolarCellSimulator(st)
    sim.illuminate_am15g(arc_layers=[(2.0, 75.0)], bandgap_eV=1.12)
    return st, sim


def test_illuminated_iv_and_ideal_diode_voc():
    st, sim = _sim()
    r = sim.sweep(np.arange(0.0, 0.651, 0.025))
    assert r.converged
    assert 15e-3 < r.jsc < 40e-3
    assert 0.45 < r.voc < 0.65
    assert 0.7 < r.ff < 0.86
    assert 0.05 < r.efficiency < 0.25
    j0 = sim.dark_saturation_current()
    voc_ideal = ideal_diode_voc(r.jsc, j0, vt=st.material.V_T)
    assert r.voc == pytest.approx(voc_ideal, abs=0.005)


def test_dark_sweep_has_no_photocurrent():
    st = SolarCellStack(layers=[(0.5, 1e19), (199.5, -1e16)])
    sim = SolarCellSimulator(st)
    r = sim.sweep([0.0, 0.3])
    assert abs(r.current_density[0]) < 1e-6
    assert r.current_density[1] < 0  # forward diode current consumes power


def test_eqe_bounds_and_blue_loss():
    st, sim = _sim()
    e = sim.eqe([400.0, 600.0, 1000.0], arc_layers=[(2.0, 75.0)], bandgap_eV=1.12)
    assert np.all(e["eqe"] >= 0) and np.all(e["eqe"] <= 1.0)
    assert np.all(e["iqe"] <= 1.0 + 1e-9)
    assert e["eqe"][0] < e["eqe"][1]  # front ohmic contact recombines blue-generated carriers


def test_abc_peak_matches_analytic():
    A, B, C = 1e7, 1e-10, 3e-29
    n_peak, iqe_max = led.abc_peak_analytic(A, B, C)
    n = np.geomspace(n_peak / 100, n_peak * 100, 20001)
    iqe = led.abc_iqe(n, A, B, C)
    k = int(np.argmax(iqe))
    assert n[k] == pytest.approx(n_peak, rel=1e-3)
    assert iqe[k] == pytest.approx(iqe_max, rel=1e-6)
    assert iqe[-1] < iqe[k]  # droop
    J = led.abc_current_density(n[::2000], A, B, C, 3e-7)
    assert led.abc_iqe_vs_current(J, A, B, C, 3e-7) == pytest.approx(iqe[::2000], rel=1e-6)


def test_radiative_and_existing_srh_auger():
    from simtcad.constants import MaterialParams
    from simtcad.device.physics import auger_recombination, srh_recombination
    m = MaterialParams()
    n = np.array([1e16]); p = np.array([1e16])
    R, dn, dp = led.radiative_recombination(n, p, 1e-10, m.ni)
    assert R[0] == pytest.approx(1e-10 * (1e32 - m.ni**2))
    assert srh_recombination(n, p, m)[0][0] > 0
    assert auger_recombination(n, p, m)[0][0] > 0
    assert led.emitted_power_density(1e17, 1.42, 0.5) == pytest.approx(0.5 * 1.42 * 1.602176634e-19 * 1e17)
