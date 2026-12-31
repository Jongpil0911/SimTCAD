"""4H-SiC material, impact ionization and drift-diode breakdown tests."""
import numpy as np
import pytest

from simtcad.device.impact import ImpactIonizationModel
from simtcad.device.impact_solver import solver_impact_material
from simtcad.device.sic import (
    baliga_sic_bv_npt, build_sic_drift_diode, build_sic_mosfet_2d, kimoto_bv_npt, sic_bv_analytic,
    sic_bv_numerical,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.materials import get_material
from simtcad.materials_sic import (
    aluminium_ionized_fraction, caughey_thomas_sic, nitrogen_ionized_fraction, sic4h_material,
    sic4h_parallel,
)


def test_material_parameters():
    m = get_material("4H-SiC")
    assert m.name == "4H-SiC"
    assert m.Eg == pytest.approx(3.26)
    assert m.eps_rel == pytest.approx(9.7)
    assert m.Nc == pytest.approx(1.69e19, rel=0.02)
    assert m.Nv == pytest.approx(2.5e19, rel=0.02)
    assert 1e-9 < m.ni < 1e-7
    assert m.E_A == pytest.approx(0.20)
    assert sic4h_parallel().eps_rel > m.eps_rel


def test_incomplete_ionization_trends():
    f = [nitrogen_ionized_fraction(N)[1] for N in (1e15, 1e16, 1e17, 1e18)]
    assert all(a > b for a, b in zip(f, f[1:]))
    assert f[0] > 0.95
    fa = [aluminium_ionized_fraction(N)[1] for N in (1e15, 1e16, 1e17, 1e18)]
    assert all(a > b for a, b in zip(fa, fa[1:]))
    # Al (200 meV) is far less ionized than N at the same doping
    assert fa[1] < f[1]


def test_caughey_thomas_limits():
    assert caughey_thomas_sic(1e10, "n") == pytest.approx(950.0, rel=1e-3)
    assert caughey_thomas_sic(1e22, "n") == pytest.approx(40.0, rel=0.05)
    # at N = Nref mobility is midway
    assert caughey_thomas_sic(2e17, "n") == pytest.approx(0.5 * (950 + 40), rel=1e-6)
    assert caughey_thomas_sic(1e16, "p") < 124.0


def test_impact_coefficients_registered():
    E = np.array([2.5e6])
    h = ImpactIonizationModel("hatakeyama", "SiC")
    an, ap, _, _ = h.coefficients(E)
    assert an[0] == pytest.approx(1.76e8 * np.exp(-3.3e7 / 2.5e6), rel=1e-9)
    assert ap[0] == pytest.approx(3.41e8 * np.exp(-2.5e7 / 2.5e6), rel=1e-9)
    assert ap[0] > an[0]  # holes dominate impact ionization in 4H-SiC along c
    n = ImpactIonizationModel("niwa", "SiC")
    an2, ap2, _, _ = n.coefficients(E)
    assert an2[0] == pytest.approx(1.43e5 * np.exp(-((4.93e6 / 2.5e6) ** 2.37)), rel=1e-9)
    mesh = build_sic_drift_diode(Nd=1e16)
    s = DeviceSolver2D(mesh, config=SolverConfig())
    assert solver_impact_material(s) == "SiC"


def test_npt_bv_matches_kimoto_with_niwa_coefficients():
    for N in (1e15, 1e16, 1e17):
        bv = sic_bv_analytic(N, model="niwa")["bv"]
        assert bv == pytest.approx(kimoto_bv_npt(N), rel=0.06)
    # BV decreases with doping
    bvs = [sic_bv_analytic(N)["bv"] for N in (1e15, 1e16, 1e17, 1e18)]
    assert all(a > b for a, b in zip(bvs, bvs[1:]))
    assert baliga_sic_bv_npt(1e16) == pytest.approx(1660, rel=0.05)


def test_punch_through_bv_increases_with_thickness():
    N = 1e16
    bvs = [sic_bv_analytic(N, W_drift_um=W)["bv"] for W in (3.0, 5.0, 8.0, 12.0)]
    assert all(a < b for a, b in zip(bvs, bvs[1:]))
    assert sic_bv_analytic(N, W_drift_um=25.0)["bv"] == pytest.approx(sic_bv_analytic(N)["bv"], rel=1e-3)


def test_numerical_pin_bv_matches_analytic():
    N = 1e17
    a = sic_bv_analytic(N)["bv"]
    m = build_sic_drift_diode(Nd=N, kind="pin", W_drift_um=3.0, nx=60)
    r = sic_bv_numerical(m, v_max=1.25 * a, dv=a / 20.0, config=SolverConfig(ptc_fallback=False))
    assert r["bv"] is not None
    assert r["bv"] == pytest.approx(a, rel=0.01)


def test_mosfet_dit_reduces_drive_current():
    ids = []
    for dit in (0.0, 5e12):
        m = build_sic_mosfet_2d(Dit_cm2=dit)
        s = DeviceSolver2D(m, config=SolverConfig(ptc_fallback=False))
        s.solve_equilibrium({k: 0.0 for k in m.contacts})
        rr = s.sweep_bias("gate", np.arange(0.0, 20.1, 2.0),
                          fixed_biases={"drain": 0.1, "source": 0.0, "bulk": 0.0})
        assert all(r.converged for r in rr)
        ids.append(abs(rr[-1].currents["drain"]))
    assert ids[1] < 0.5 * ids[0]


def test_schottky_thermionic_bc_pins_contact_carriers_and_reaches_bv():
    N = 1e17
    a = sic_bv_analytic(N)["bv"]
    m = build_sic_drift_diode(Nd=N, kind="schottky", W_drift_um=3.0, nx=60)
    assert m.contacts["anode"].kind == "schottky"
    assert m.contacts["anode"].schottky_blocking is False
    r = sic_bv_numerical(m, v_max=1.25 * a, dv=a / 20.0, config=SolverConfig(ptc_fallback=False))
    assert r["bv"] is not None
    assert r["bv"] == pytest.approx(a, rel=0.01)
    s = r["solver"]
    # barrier-limited surface densities are independent of the reverse bias
    nc = s.node_Nc[0]
    assert s.n.ravel()[0] == pytest.approx(nc * np.exp(-1.2 / s.V_T), rel=1e-6)


def test_blocking_schottky_gate_keeps_free_carriers():
    # default Schottky contacts (GaN HEMT gates) stay blocking: no carrier Dirichlet
    m = build_sic_drift_diode(Nd=1e16, kind="pin", W_drift_um=5.0, nx=40)
    s = DeviceSolver2D(m, config=SolverConfig())
    assert not s.schottky_thermionic_mask.any()
