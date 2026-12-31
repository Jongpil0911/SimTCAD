"""Tests for the license triage tool using synthetic TCAD project fixtures."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
import sys

import pytest

from simtcad.triage import capabilities as cap
from simtcad.triage.pipeline import TriageOptions, run_triage
from simtcad.triage.deck_device import parse_device_deck
from simtcad.triage.deck_project import GTree, scan_tree, substitute, tool_kind

FIX = Path(__file__).parent / "fixtures" / "triage"


@pytest.fixture(scope="module", autouse=True)
def fixtures():
    spec = importlib.util.spec_from_file_location("make_fixtures", FIX / "make_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def _records(out: Path) -> dict[str, dict]:
    return {r["run_id"]: r for r in json.loads((out / "triage_runs.json").read_text())}


def test_substitute_params_and_expressions():
    text, missing = substitute('a=@Lg@ b=@<Lg*0.5>@ c=@node@ d=@Nope@', {"Lg": "2.0"}, node=7)
    assert "a=2.0" in text and "b=1.0" in text and "c=7" in text
    assert missing == ["Nope"]


def test_gtree_node_parameters():
    tree = GTree.parse((FIX / "si_mosfet" / "gtree.dat").read_text())
    assert tree.node_params(9)["Lg"] == "0.5"
    assert tree.node_params(5)["Lg"] == "1.0"
    kinds = sorted(tool_kind(t.tool) for _, t in tree.tool_nodes())
    assert kinds.count("device") == 2


def test_feature_extraction_hemt():
    f = parse_device_deck((FIX / "gan_hemt" / "H_IdVg_des.cmd").read_text())
    for key in ("polarization", "thermionic_heterointerface", "traps", "contact.schottky"):
        assert key in f.physics
    assert "AlGaN" in f.materials


def test_dry_run_classification(tmp_path):
    summary = run_triage(TriageOptions(path=str(FIX), output=str(tmp_path)))
    rec = _records(tmp_path)
    assert rec["si_diode:n5"]["category"] == "RUN_SIMTCAD"
    assert rec["si_diode:n6"]["category"] == "RUN_SIMTCAD"
    assert rec["si_mosfet:n5"]["category"] == "RUN_SIMTCAD"
    assert rec["si_mosfet:n9"]["category"] == "RUN_SIMTCAD"
    assert rec["si_mosfet_lombardi:IdVg_des.cmd"]["category"] == "RUN_SIMTCAD_WITH_CAVEAT"
    gan = rec["gan_hemt:n4"]
    assert gan["device_type"] == "gan_hemt_dmode"
    assert gan["base_category"] in ("RUN_SIMTCAD", "RUN_SIMTCAD_WITH_CAVEAT")
    assert rec["mos_transient:Tr_des.cmd"]["category"] in ("RUN_SIMTCAD", "RUN_SIMTCAD_WITH_CAVEAT")
    assert "solve.transient" in rec["mos_transient:Tr_des.cmd"]["features"]
    bv = rec["mos_bv:BV_des.cmd"]
    assert bv["category"] in ("RUN_SIMTCAD", "RUN_SIMTCAD_WITH_CAVEAT")
    assert "recomb.avalanche" in bv["features"]
    assert not bv["blocking"]
    converted = tomllib.loads(Path(bv["simtcad"]["deck"]).read_text())
    assert converted["solve"]["mode"] == "breakdown"
    assert converted["solve"]["terminal"] == "drain"
    assert converted["solve"]["stop"] == 60.0
    assert converted["physics"]["avalanche_model"] == "van_overstraeten"
    assert cap.lookup("recomb.avalanche").status == cap.SUPPORTED
    assert cap.lookup("ionization_integrals").status == cap.SUPPORTED
    assert rec["mos_bv_done:n3"]["has_existing_result"] is True
    assert rec["mos_bv_done:n3"]["category"] in ("RUN_SIMTCAD", "RUN_SIMTCAD_WITH_CAVEAT")
    assert rec["mos_3d:IdVg_des.cmd"]["category"] in ("RUN_SIMTCAD", "RUN_SIMTCAD_WITH_CAVEAT")
    assert rec["mos_3d:IdVg_des.cmd"]["dimension"] == 3
    assert "dim.3d" in rec["mos_3d:IdVg_des.cmd"]["features"]
    assert rec["nmos_process:nmos_fps.cmd"]["category"] == "RUN_SIMTCAD"
    assert rec["nmos_process:nmos_fps.cmd"]["simtcad"]["converted"] is True
    assert rec["si_mosfet:n3"]["category"] == "STRUCTURE_ONLY"
    # same physics, different parameters -> same batch
    assert rec["si_diode:n5"]["physics_group"] == rec["si_diode:n6"]["physics_group"]
    assert rec["si_diode:n5"]["batch_size"] == 2
    for name in ("triage_report_ko.md", "triage_report_ko.html", "triage_runs.csv", "unsupported_runs.sh"):
        assert (tmp_path / name).exists()
    assert summary["mode"] == "dry-run"
    assert summary["counts"].get("UNSUPPORTED", 0) == 0


def test_run_executes_converted_decks(tmp_path):
    run_triage(TriageOptions(path=str(FIX), output=str(tmp_path), run=True, jobs=2))
    rec = _records(tmp_path)
    for rid in ("si_diode:n5", "si_mosfet:n5", "si_mosfet:n9"):
        assert rec[rid]["simtcad"]["converged"] is True, rec[rid]["simtcad"]
        assert rec[rid]["category"] == "RUN_SIMTCAD"
    cal = rec["si_mosfet:n5"]["calibration"]
    assert cal["ok"] and cal["confidence"] == "high"
    assert abs(cal["dvth_mV"]) < 20
    for rid in ("gan_hemt:n4", "mos_transient:Tr_des.cmd", "mos_3d:IdVg_des.cmd", "nmos_process:nmos_fps.cmd"):
        assert rec[rid]["simtcad"].get("converged") is True, (rid, rec[rid]["simtcad"])
        assert rec[rid]["category"] != "UNSUPPORTED"
    bv = rec["mos_bv:BV_des.cmd"]
    assert bv["category"] != "UNSUPPORTED"
    assert bv["simtcad"]["converged"] is True, bv["simtcad"]
    assert 10.0 < bv["simtcad"]["metrics"]["bv_V"] < 13.0
    if not cap.gan_available():
        assert rec["gan_hemt:n4"]["category"] == "UNSUPPORTED"
        assert any("GaN" in x for x in rec["gan_hemt:n4"]["reasons"])


def test_cli(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "simtcad.cli", "triage", str(FIX), "-o", str(tmp_path)],
        capture_output=True, text=True,
        env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["runs_total"] > 0


def test_scan_finds_projects():
    runs = scan_tree(FIX)
    projects = {r.project for r in runs}
    assert {"si_diode", "si_mosfet", "gan_hemt", "nmos_process"} <= projects


def test_classification_independent_of_checkout_path(tmp_path):
    """A checkout directory whose name contains 'gan' (e.g. simtcad-fdgan) must not
    turn Si decks into GaN HEMTs: only project/label/deck file names are hints."""
    import shutil
    root = tmp_path / "simtcad-fdgan" / "tests" / "fixtures" / "triage"
    shutil.copytree(FIX, root, ignore=shutil.ignore_patterns("__pycache__"))
    run_triage(TriageOptions(path=str(root), output=str(tmp_path / "out")))
    rec = _records(tmp_path / "out")
    assert rec["si_diode:n5"]["device_type"] == "pn_diode"
    for rid in ("si_mosfet:n5", "mos_bv:BV_des.cmd", "mos_3d:IdVg_des.cmd", "mos_transient:Tr_des.cmd"):
        assert rec[rid]["device_type"] == "mosfet", (rid, rec[rid]["device_type"])
    assert rec["gan_hemt:n4"]["device_type"] == "gan_hemt_dmode"
    assert sum(1 for r in rec.values() if r["category"] == "UNSUPPORTED") == 0


def test_merged_capabilities_matrix():
    from simtcad.triage import capabilities as cap

    for key in ("thermode", "self_heating", "eq.temperature", "optics", "eq.quantum", "quantum.density_gradient", "dim.3d"):
        assert cap.lookup(key).status == cap.SUPPORTED, key
    for key in ("hydrodynamic", "eq.hydrodynamic", "mixed_mode", "eq.circuit"):
        assert cap.lookup(key).status == cap.UNSUPPORTED, key
