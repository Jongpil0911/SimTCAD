"""Tests for DTCO parasitic extraction, model cards and wire RC netlists."""

from __future__ import annotations

import pytest

from simtcad.dtco.bsim4 import BSIM4ModelCard
from simtcad.dtco.circuits import build_ring_oscillator_netlist


def test_overlap_plate_capacitance_analytic() -> None:
    """Plate overlap capacitance is eps_ox * L_ov / t_ox."""
    from simtcad.constants import EPS_0
    from simtcad.dtco.parasitics import EPS_OX

    cox = EPS_OX / 15e-7
    c_plate = cox * 0.10e-4
    assert EPS_OX == pytest.approx(3.9 * EPS_0)
    assert c_plate == pytest.approx(2.302e-12, rel=2e-3)


def test_tlm_contact_resistance_formula() -> None:
    """TLM contact resistance matches R_c = sqrt(rho_c Rsh) coth(L_c / L_T) per unit width."""
    import math
    from simtcad.dtco.parasitics import ResistanceSpec, contact_resistance_tlm, sheet_resistance

    spec = ResistanceSpec()
    r = contact_resistance_tlm("nmos", spec)
    rsh = sheet_resistance("nmos", spec)
    lt_cm = math.sqrt(spec.rho_c_ohm_cm2 / rsh)
    rc = math.sqrt(spec.rho_c_ohm_cm2 * rsh) / math.tanh(spec.contact_len_um * 1e-4 / lt_cm)
    assert r["tag"] == "analytic"
    assert r["lt_um"] == pytest.approx(lt_cm * 1e4, rel=1e-9)
    assert r["rc_ohm_um"] == pytest.approx(rc * 1e4, rel=1e-9)
    assert r["rdsw_ohm_um"] == pytest.approx(2.0 * r["r_side_ohm_um"], rel=1e-12)
    assert r["rsh_ohm_sq"] == pytest.approx(404.1, rel=0.02)


def test_junction_abrupt_reference() -> None:
    """Abrupt-junction Cj0 = sqrt(q eps N / (2 Vbi)) for the 1e19/1e17 junction."""
    import math
    from simtcad.constants import Q_E
    from simtcad.dtco.parasitics import EPS_SI, NI_SI, V_T

    vbi = V_T * math.log(1e19 * 1e17 / NI_SI**2)
    cj0 = math.sqrt(Q_E * EPS_SI * (1e19 * 1e17) / (1e19 + 1e17) / (2.0 * vbi))
    assert vbi == pytest.approx(0.9524, rel=2e-3)
    assert cj0 == pytest.approx(9.288e-8, rel=2e-3)


def test_parasitic_card_uses_ngspice_junction_names() -> None:
    """Junction parameters are emitted with source/drain-specific ngspice names only when enabled."""
    from simtcad.dtco.parasitics_circuit import LayoutSpec, apply_parasitics, instance_suffix, layout_areas

    base = BSIM4ModelCard(name="nch_test", polarity="nmos", vth0=0.6, u0=0.06)
    assert "cjs=" not in base.to_spice()
    card = apply_parasitics(
        base,
        cgso_F_per_m=2.223e-10,
        rdsw_ohm_um=294.5,
        junction={"cj_F_per_m2": 9.272e-4, "mj": 0.494, "pb_V": 0.967,
                  "cjsw_F_per_m": 2.736e-10, "mjsw": 0.604, "pbsw_V": 0.764},
    )
    spice = card.to_spice()
    for key in ("cjs=", "cjd=", "mjs=", "pbs=", "cjsws=", "mjsws=", "pbsws="):
        assert key in spice
    assert "\n+ cj=" not in spice
    assert instance_suffix(base, 2e-6, LayoutSpec()) == ""
    suffix = instance_suffix(card, 2e-6, LayoutSpec(sd_len_um=0.5))
    assert "AS=1.000000e-12" in suffix
    assert "PS=2.000000e-06" in suffix
    areas = layout_areas(4e-6, LayoutSpec(sd_len_um=1.0))
    assert areas["ad"] == pytest.approx(4e-12)
    assert areas["pd"] == pytest.approx(4e-6)


def test_wire_pi_model_netlist() -> None:
    """Wire pi-model splits the wire capacitance and keeps the lumped load on the receiver."""
    from simtcad.dtco.parasitics_circuit import LayoutSpec, WireSpec

    nmos = BSIM4ModelCard(name="nch_test", polarity="nmos", vth0=0.6, u0=0.06, parasitics=True)
    pmos = BSIM4ModelCard(name="pch_test", polarity="pmos", vth0=-0.6, u0=0.025, parasitics=True)
    wire = WireSpec(length_um=20.0, r_ohm_per_um=0.10, c_fF_per_um=0.20)
    assert wire.r_ohm == pytest.approx(2.0)
    assert wire.c_f == pytest.approx(4.0e-15)
    net = build_ring_oscillator_netlist(nmos, pmos, stages=5, cload_f=10e-15, layout=LayoutSpec(), wire=wire)
    assert "Rw" in net
    assert "Cwa" in net and "Cwb" in net
    assert "AS=" in net and "PD=" in net
    plain = build_ring_oscillator_netlist(nmos, pmos, stages=5, cload_f=10e-15)
    assert "Cwa" not in plain
