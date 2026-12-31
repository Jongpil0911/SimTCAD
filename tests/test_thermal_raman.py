"""Quick checks for thermal-resistance extraction and literature-comparison bookkeeping."""
from pathlib import Path
import importlib.util
import json

import numpy as np
import pytest

from simtcad.device.thermal3d import solve_3d

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("selfheat_raman", ROOT / "scripts" / "selfheat_raman.py")
raman = importlib.util.module_from_spec(spec)
spec.loader.exec_module(raman)


def test_3d_uniform_heating_multilayer_analytic():
    # Analytic: uniform flux through parallel layers, dT = q (t_gan/k_gan + t_sub/k_sub + TBR).
    t_sub, t_gan, power, width, length, tbr = 100.0, 2.0, 2.0, 50.0, 10.0, 3.3e-8
    r = solve_3d("si", t_sub, power, width, t_gan, length, length, width, tbr=tbr, nonlinear=False)
    q = power * 1000.0 / (length * 1e-6)
    expected = q * (t_gan * 1e-6 / 200.0 + t_sub * 1e-6 / 148.0 + tbr)
    # The heat is deposited at the centre of the top GaN cell, so half of that cell is omitted.
    half_top = q * (t_gan / 8.0) * 1e-6 / 2.0 / 200.0
    actual = r["T_peak_K"] - 300.0
    assert actual == pytest.approx(expected - half_top, rel=1e-6)


def test_2d_substrate_ordering_and_linear_scaling():
    values = {}
    for sub in ("sic", "si", "sapphire"):
        values[sub] = raman.solve_case(sub, 100.0, 2.0, nonlinear=False)["Rth_peak_Kmm_W"]
    assert 0 < values["sic"] < values["si"] < values["sapphire"]
    twice = raman.solve_case("sic", 100.0, 4.0, nonlinear=False)["Rth_peak_Kmm_W"]
    assert twice == pytest.approx(values["sic"], rel=1e-8)


def test_published_summary_contains_only_tagged_matching_results():
    summary = ROOT / "results" / "selfheat" / "summary.json"
    if not summary.is_file():
        pytest.skip("results/ is not part of the public source release")
    d = json.loads(summary.read_text())
    for key in ("T4-1_slab", "T4-2_multilayer", "spreading_2d"):
        assert d[key]["reference"]["tag"] == "analytic"
    comps = d["raman_comparison"]["comparisons"]
    assert comps
    for c in comps:
        ref = c["reference"]
        assert c["status"] == "matched"
        assert ref["tag"] in ("measured", "simulated-literature", "analytic")
        assert ref["doi"] and ref["location"]
        err = c["simulation"]["Rth_peak_Kmm_W"] / ref["Rth_Kmm_W"] - 1.0
        assert err == pytest.approx(c["relative_error"])
        assert abs(err) <= 0.20
    assert all(np.isfinite(c["simulation"]["T_peak_K"]) for c in comps)
