"""Fast tests for impact ionization and breakdown (analytic, no long sweeps)."""
import time

import numpy as np
import pytest

from simtcad.device.breakdown import (
    abrupt_bv_analytic, build_abrupt_junction, cao_gan_bv, gan_abrupt_bv,
    ionization_integral_bv, sze_gibbons_bv,
)
from simtcad.device.impact import (
    GAN_CAO_ELECTRON, GAN_CAO_HOLE, SI_OC_ELECTRON, SI_OC_HOLE, SI_VO_ELECTRON, SI_VO_HOLE,
    ImpactIonizationModel, chynoweth, okuto_crowell,
)
from simtcad.device.ionization_integral import ionization_integrals
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig


def test_van_overstraeten_coefficients():
    # Van Overstraeten & de Man (1970), abstract values at 300 K
    E = np.array([3.0e5])
    an, _ = chynoweth(E, SI_VO_ELECTRON)
    ap, _ = chynoweth(E, SI_VO_HOLE)
    assert an[0] == pytest.approx(7.03e5 * np.exp(-1.231e6 / 3.0e5), rel=1e-12)
    assert ap[0] == pytest.approx(1.582e6 * np.exp(-2.036e6 / 3.0e5), rel=1e-12)
    E = np.array([5.0e5])
    ap, _ = chynoweth(E, SI_VO_HOLE)
    assert ap[0] == pytest.approx(6.71e5 * np.exp(-1.693e6 / 5.0e5), rel=1e-12)
    # continuity of the hole fit at the 4e5 V/cm switch (both branches agree within ~1 %)
    lo, _ = chynoweth(np.array([4.0e5 - 1.0]), SI_VO_HOLE)
    hi, _ = chynoweth(np.array([4.0e5]), SI_VO_HOLE)
    assert abs(hi[0] / lo[0] - 1.0) < 0.02


def test_okuto_crowell_coefficients():
    E = np.array([3.0e5])
    an, dan = okuto_crowell(E, SI_OC_ELECTRON)
    ap, _ = okuto_crowell(E, SI_OC_HOLE)
    assert an[0] == pytest.approx(0.426 * 3e5 * np.exp(-((4.81e5 / 3e5) ** 2)), rel=1e-12)
    assert ap[0] == pytest.approx(0.243 * 3e5 * np.exp(-((6.53e5 / 3e5) ** 2)), rel=1e-12)
    h = 10.0
    fd = (okuto_crowell(E + h, SI_OC_ELECTRON)[0] - okuto_crowell(E - h, SI_OC_ELECTRON)[0]) / (2 * h)
    assert dan[0] == pytest.approx(fd[0], rel=1e-5)


def test_cao_gan_temperature_dependence():
    E = np.array([2.8e6])
    for T in (298.0, 398.0):
        an, _ = chynoweth(E, GAN_CAO_ELECTRON, T)
        ap, _ = chynoweth(E, GAN_CAO_HOLE, T)
        a_n = 2.77e8 * (1 + 3.09e-3 * (T - 298))
        b_n = 3.20e7 * (1 + 5.03e-4 * (T - 298))
        a_p = 8.53e6 * (1 + 3.23e-3 * (T - 298))
        b_p = 1.48e7 * (1 + 7.02e-4 * (T - 298))
        assert an[0] == pytest.approx(a_n * np.exp(-b_n / 2.8e6), rel=1e-12)
        assert ap[0] == pytest.approx(a_p * np.exp(-b_p / 2.8e6), rel=1e-12)
    cold = ImpactIonizationModel("cao", material="GaN", T=298.0).coefficients(E)[0]
    hot = ImpactIonizationModel("cao", material="GaN", T=398.0).coefficients(E)[0]
    assert hot[0] < cold[0]


def test_ionization_integral_equal_coefficients():
    # alpha_n = alpha_p = const  ->  I = alpha * W
    x = np.linspace(0.0, 1e-4, 501)
    E = np.full_like(x, 3e5)
    m = ImpactIonizationModel("van_overstraeten")
    an, ap, _, _ = m.coefficients(E, E)
    r = ionization_integrals(x, E, m)
    # unequal coefficients: compare with the closed form I_n = an (exp((ap-an) W) - 1)/(ap - an)
    W = x[-1]
    a, b = an[0], ap[0]
    assert r["I_n"] == pytest.approx(a * (np.exp((b - a) * W) - 1) / (b - a), rel=1e-6)
    assert r["I_p"] == pytest.approx(b * (np.exp((a - b) * W) - 1) / (a - b), rel=1e-6)


def test_analytic_si_bv_matches_okuto_crowell_range():
    for Nd in (1e15, 1e16, 1e17):
        oc = abrupt_bv_analytic(Nd, "okuto_crowell")["bv"]
        assert abs(oc / sze_gibbons_bv(Nd) - 1.0) < 0.16
    # mesh-independent analytic result agrees with the numerical solution
    mesh = build_abrupt_junction(Nd=1e16, nx=160)
    s = DeviceSolver2D(mesh, config=SolverConfig(max_newton_iter=80))
    ii = ionization_integral_bv(s, "anode", -120.0, model="okuto_crowell")
    assert ii["bv"] == pytest.approx(abrupt_bv_analytic(1e16, "okuto_crowell")["bv"], rel=0.03)


def test_unconverged_integral_point_raises():
    mesh = build_abrupt_junction(Nd=1e15, nx=120)
    s = DeviceSolver2D(mesh, config=SolverConfig(max_newton_iter=80))
    s.solve_equilibrium()
    with pytest.raises(RuntimeError):
        ionization_integral_bv(s, "anode", -600.0, dv=300.0)


def test_gan_bv_vs_cao_eq9():
    for Nd in (1e15, 1e16, 1e17):
        bv = gan_abrupt_bv(Nd)["bv"]
        assert abs(bv / cao_gan_bv(Nd) - 1.0) < 0.10
    assert gan_abrupt_bv(1e16, T=398.0)["bv"] > gan_abrupt_bv(1e16, T=298.0)["bv"]


def test_runtime_budget():
    t0 = time.time()
    abrupt_bv_analytic(1e16)
    assert time.time() - t0 < 10.0
