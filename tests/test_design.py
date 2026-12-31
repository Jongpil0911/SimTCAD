"""Tests for the Blender-style 2D structure design API (simtcad.design)."""

from __future__ import annotations

import numpy as np
import pytest

import simtcad as ot
from simtcad.design import GeometryError, Structure2D
from simtcad.design_presets import design_gan_hemt, design_mosfet, design_pn_diode
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d, build_mosfet_2d, build_pn_diode_2d


def _mesh_equal(a, b) -> list[str]:
    from dataclasses import fields
    diffs = []
    for f in fields(b):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if isinstance(vb, np.ndarray):
            ok = isinstance(va, np.ndarray) and np.array_equal(va, vb)
        elif isinstance(vb, dict):
            ok = set(va) == set(vb) and all(
                np.array_equal(va[k].node_indices, vb[k].node_indices) if f.name == "contacts" else va[k] == vb[k]
                for k in vb)
        elif isinstance(vb, list):
            ok = len(va) == len(vb) and all(
                all(np.array_equal(getattr(x, n), getattr(y, n)) if isinstance(getattr(y, n), np.ndarray)
                    else getattr(x, n) == getattr(y, n) for n in y.__dataclass_fields__)
                for x, y in zip(va, vb))
        else:
            ok = va == vb
        if not ok:
            diffs.append(f.name)
    return diffs


# -- geometry --------------------------------------------------------------- #

def test_boolean_areas():
    s = Structure2D("b", background="SiO2")
    a = s.rect("a", (0, 0), (2, 1), helper=True)
    c = s.circle("c", (2, 0.5), 0.5, helper=True, segments=720)
    u = s.union("u", a, c)
    h = s.rect("h", (0.5, 0.2), (1.0, 0.8), helper=True)
    d = s.subtract("d", u, h)
    assert a.area() == pytest.approx(2.0, rel=1e-3)
    assert c.area() == pytest.approx(np.pi * 0.25, rel=1e-3)
    assert u.area() == pytest.approx(2.0 + 0.5 * np.pi * 0.25, rel=2e-3)
    assert d.area() == pytest.approx(2.0 + 0.5 * np.pi * 0.25 - 0.3, rel=2e-3)
    e = s.rect("e", (0, 0), (1, 1), helper=True)
    f = s.rect("f", (0.5, 0), (1.5, 1), helper=True)
    i = s.intersect("i", e, f, helper=True)
    assert i.area() == pytest.approx(0.5, rel=1e-3)
    # consumed operands are no longer part of the device
    assert not a.alive and not u.alive
    assert [r.name for r in s._physical_regions()] == ["d"]


def test_polygon_and_circle_rasterisation():
    s = Structure2D("tri", background="SiO2")
    s.polygon("tri", [(0, 0), (2, 0), (0, 2)], material="Si")
    s.mesh(max_size=0.02)
    m = s.build()
    si_area = float(np.sum(np.outer(np.diff(m.y), np.diff(m.x))[m.cell_region == 1])) * 1e8
    assert si_area == pytest.approx(2.0, rel=0.03)


def test_overlap_without_priority_raises():
    s = Structure2D("o")
    s.rect("a", (0, 0), (2, 1), material="Si")
    s.rect("b", (1, 0), (3, 1), material="SiO2")
    with pytest.raises(GeometryError, match="priority"):
        s.build()
    s.set_priority("a", 1)
    s.set_priority("b", 2)
    m = s.build()
    # legacy Si/SiO2 meshes carry no material table: 1 = Si, 2 = SiO2
    names = {1: "Si", 2: "SiO2"}
    xc = 0.5 * (m.x[:-1] + m.x[1:]) * 1e4
    assert names[int(m.cell_region[0, np.argmin(np.abs(xc - 1.5))])] == "SiO2"


def test_uncovered_domain_raises_unless_background():
    s = Structure2D("u")
    s.rect("a", (0, 0), (1, 1))
    s.rect("b", (2, 0), (3, 1))
    with pytest.raises(GeometryError, match="not covered"):
        s.build()
    s2 = Structure2D("u2", background="SiO2")
    s2.rect("a", (0, 0), (1, 1))
    s2.rect("b", (2, 0), (3, 1))
    assert s2.build().cell_region.shape[1] > 2


def test_ohmic_contact_must_touch_semiconductor():
    s = Structure2D("c")
    s.rect("ox", (0, 0), (2, 1), material="SiO2")
    s.contact("bad", side="left")
    with pytest.raises(ot.DesignError, match="semiconductor"):
        s.build()
    s2 = Structure2D("c2")
    s2.rect("si", (0, 0), (2, 1), material="Si")
    s2.rect("ox", (0, 1), (2, 1.5), material="SiO2")
    s2.contact("floating", at=(0.5, 1.2, 1.0, 1.2))
    with pytest.raises(ot.DesignError, match="no mesh node"):
        s2.build()


def test_gate_on_region_uses_exposed_surface():
    s = Structure2D("g")
    s.rect("sub", (0, 0), (2, 1))
    ox = s.rect("ox", (0.5, 1), (1.5, 1.02), material="SiO2")
    s.rect("l", (0, 1), (0.5, 1.02), material="SiO2")
    s.rect("r", (1.5, 1), (2, 1.02), material="SiO2")
    s.contact("gate", on=ox, kind="gate")
    s.contact("bulk", side="bottom")
    m = s.build()
    c = m.contacts["gate"]
    assert np.allclose(m.y[c.node_indices // m.nx] * 1e4, 1.02)
    xg = m.x[c.node_indices % m.nx] * 1e4
    assert xg.min() == pytest.approx(0.5) and xg.max() == pytest.approx(1.5)


# -- doping ----------------------------------------------------------------- #

def test_doping_profiles_match_analytic():
    from scipy.special import erf
    s = Structure2D("p")
    sub = s.rect("sub", (0, 0), (2, 1))
    s.dope(sub, "boron", 1e15)
    s.dope(sub, "arsenic", peak=1e19, profile="gaussian", center=(1.0, 1.0), sigma=(0.3, 0.1))
    s.dope((0, 0, 0.5, 1), "phosphorus", profile="erf", peak=1e18, position=0.5, sigma=0.1, axis="x", side="+")
    s.mesh(max_size=0.02)
    m = s.build()
    X, Y = np.meshgrid(m.x * 1e4, m.y * 1e4)
    g = 1e19 * np.exp(-0.5 * ((X - 1) / 0.3) ** 2 - 0.5 * ((Y - 1) / 0.1) ** 2)
    e = np.where((X <= 0.5 + 1e-12), 0.5e18 * (1 + erf((X - 0.5) / (np.sqrt(2) * 0.1))), 0.0)
    e = np.where(X >= -1e-12, e, 0.0)
    Nd = 0.5 * (m.total_doping + m.net_doping)
    Na = 0.5 * (m.total_doping - m.net_doping)
    assert np.allclose(Nd, g + e, rtol=1e-12, atol=1e4)
    assert np.allclose(Na, 1e15)


def test_replace_doping_and_unknown_species():
    s = Structure2D("r")
    sub = s.rect("sub", (0, 0), (1, 1))
    s.dope(sub, "boron", 1e17)
    s.dope((0, 0.8, 0.3, 1), "arsenic", 1e20, combine="replace")
    m = s.build()
    assert m.net_doping.max() == pytest.approx(1e20)
    with pytest.raises(ot.DesignError, match="unknown dopant"):
        s.dope(sub, "unobtainium", 1e16)


# -- recording, script and file round trips --------------------------------- #

def _rich_structure() -> Structure2D:
    s = Structure2D("demo", background="SiO2")
    body = s.rect("body", (0, 0), (3, 1), material="Si", priority=1)
    well = s.circle("well", (1.5, 1.0), 0.4, material="Si", priority=2)
    cut = s.polygon("cut", [(2.6, 0.8), (3.0, 0.8), (3.0, 1.0), (2.6, 1.0)], helper=True)
    s.subtract("body_cut", body, cut, priority=1)
    s.dope("body_cut", "boron", 1e16)
    s.dope(well, "phosphorus", peak=1e19, profile="gaussian", center=(1.5, 1.0), sigma=0.2)
    s.contact("left", side="left")
    s.contact("right", side="right")
    s.mesh(max_size=0.05)
    s.refine((1.0, 0.5, 2.0, 1.0), 0.02)
    return s


def test_history_records_python_calls():
    s = _rich_structure()
    h = s.history
    assert h[0] == "body = s.rect('body', (0.0, 0.0), (3.0, 1.0), material='Si', priority=1)"
    assert any(line.startswith("well = s.circle(") for line in h)
    assert any("s.subtract('body_cut', body, cut" in line for line in h)
    assert len(h) == len(s.operations) == 10


def test_script_and_file_round_trip(tmp_path):
    s = _rich_structure()
    m0 = s.build()
    script = tmp_path / "demo.py"
    s.to_script(script)
    s1 = Structure2D.from_script(script)
    ots = tmp_path / "demo.ots"
    s.save(ots)
    s2 = Structure2D.load(ots)
    for other in (s1, s2):
        assert other.to_script() == s.to_script()
        assert other.history == s.history
        m = other.build()
        assert _mesh_equal(m, m0) == []
        assert set(m.contacts) == {"left", "right"}


def test_plots(tmp_path):
    s = design_mosfet()
    for what in ("materials", "doping", "mesh"):
        p = s.plot(what, tmp_path / f"{what}.png")
        assert p.exists() and p.stat().st_size > 1000
    assert s.plot("doping", tmp_path / "abs.png", doping="abs").exists()


# -- preset equivalence ----------------------------------------------------- #

def _rel(a, b, floor_rel=1e-6):
    a, b = np.asarray(a), np.asarray(b)
    m = np.abs(b) > floor_rel * np.abs(b).max()
    return float(np.max(np.abs(a[m] - b[m]) / np.abs(b[m])))


@pytest.mark.parametrize("name", ["diode", "mosfet", "hemt"])
def test_preset_mesh_identical(name):
    if name == "diode":
        ref, s = build_pn_diode_2d(), None
        s = design_pn_diode(grid=(ref.x, ref.y), units="cm")
    elif name == "mosfet":
        ref = build_mosfet_2d()
        s = design_mosfet(grid=(ref.x, ref.y), units="cm")
    else:
        ref = build_gan_hemt_dmode_2d()
        s = design_gan_hemt(grid=(ref.x, ref.y), units="cm")
    assert _mesh_equal(s.build(), ref) == []


def test_preset_diode_iv_identical():
    ref = build_pn_diode_2d()
    d1 = ot.Device.from_mesh(ref, device_type="pn_diode")
    d2 = design_pn_diode(grid=(ref.x, ref.y), units="cm").to_device(device_type="pn_diode")
    for d in (d1, d2):
        d.set_models(mobility="caughey_thomas", srh=True, statistics="boltzmann")
    v = np.linspace(0, 0.7, 8)
    a = d1.sweep("anode", v)
    b = d2.sweep("anode", v)
    assert b.converged
    assert np.array_equal(a.currents["anode"], b.currents["anode"])


def test_preset_mosfet_iv_identical():
    ref = build_mosfet_2d()
    d1 = ot.Device.from_mesh(ref, device_type="mosfet")
    d2 = design_mosfet(grid=(ref.x, ref.y), units="cm").to_device(device_type="mosfet")
    for d in (d1, d2):
        d.set_models(mobility="caughey_thomas", srh=True, auger=True, statistics="fermi")
    v = np.linspace(0, 1.8, 10)
    a = d1.sweep("gate", v, fixed={"drain": 0.05})
    b = d2.sweep("gate", v, fixed={"drain": 0.05})
    assert b.converged
    assert np.array_equal(a.currents["drain"], b.currents["drain"])


def test_preset_gan_hemt_iv_identical():
    from simtcad.device.solver2d import DeviceSolver2D
    ref = build_gan_hemt_dmode_2d()
    cfg = ot.gan_hemt().config
    m = design_gan_hemt(grid=(ref.x, ref.y), units="cm").build()
    v = np.array([0.0, -2.0, -4.0])
    out = []
    for mesh in (ref, m):
        st = DeviceSolver2D(mesh, config=cfg).sweep_bias("gate", v, fixed_biases={"drain": 0.1},
                                                         reset_equilibrium=True)
        assert all(x.converged for x in st)
        out.append([x.currents["drain"] for x in st])
    assert np.array_equal(out[0], out[1])


def test_auto_mesh_diode_close_to_preset():
    ref = build_pn_diode_2d()
    d1 = ot.Device.from_mesh(ref, device_type="pn_diode")
    d2 = design_pn_diode().to_device(device_type="pn_diode")
    for d in (d1, d2):
        d.set_models(mobility="caughey_thomas", srh=True, statistics="boltzmann")
    v = np.linspace(0, 0.7, 8)
    a = d1.sweep("anode", v)
    b = d2.sweep("anode", v)
    assert _rel(b.currents["anode"], a.currents["anode"]) < 0.01
