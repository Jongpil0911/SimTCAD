"""Tests for the stable public Python scripting API (simtcad.api) and examples/python/ scripts."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import simtcad as ot
from simtcad.compat import read_plt

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples" / "python"
FIXTURES = Path(__file__).parent / "fixtures" / "triage"


def _run_example(script_name: str, out_dir: Path) -> dict:
    path = EXAMPLES_DIR / script_name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main(out_dir)


def test_top_level_exports_and_structure_builder(tmp_path: Path) -> None:
    for sym in ("Device", "Structure", "SolveResult", "SweepResult", "load", "pn_diode", "mosfet", "gan_hemt"):
        assert hasattr(ot, sym)

    st = ot.Structure(x_um=np.linspace(0.0, 2.0, 25), y_um=np.linspace(0.0, 0.5, 4))
    st.add_region("si", x=(0.0, 2.0), y=(0.0, 0.5), material="Silicon")
    st.add_doping(x=(0.0, 1.0), y=(0.0, 0.5), Na=1e16)
    st.add_doping(x=(1.0, 2.0), y=(0.0, 0.5), Nd=1e16)
    st.add_contact("anode", side="left")
    st.add_contact("cathode", side="right")

    dev = ot.Device.from_structure(st, device_type="pn_diode")
    dev.set_models(mobility="caughey_thomas", srh=True, statistics="boltzmann")
    res = dev.solve(bias={"anode": 0.4})
    assert isinstance(res, ot.SolveResult)
    assert res.converged
    assert res.psi.shape == (4, 25)

    vtu = res.to_vtk(tmp_path / "single.vtu")
    assert ET.parse(vtu).getroot().tag == "VTKFile"
    png, _ = res.plot("psi", out=tmp_path / "single_psi.png")
    assert png.is_file() and png.stat().st_size > 1000


def test_example_pn_diode_iv(tmp_path: Path) -> None:
    metrics = _run_example("pn_diode_iv.py", tmp_path / "diode")
    assert isinstance(metrics, dict)
    assert (tmp_path / "diode" / "pn_diode_iv.png").is_file()
    assert (tmp_path / "diode" / "pn_diode_iv.csv").is_file()
    assert (tmp_path / "diode" / "pn_diode_fields.vtu").is_file()
    plt_data = read_plt(tmp_path / "diode" / "pn_diode_iv.plt")
    assert "anode OuterVoltage" in plt_data


def test_example_mosfet_idvg(tmp_path: Path) -> None:
    metrics = _run_example("mosfet_idvg.py", tmp_path / "mosfet")
    assert isinstance(metrics, dict)
    assert (tmp_path / "mosfet" / "mosfet_idvg.png").is_file()
    assert (tmp_path / "mosfet" / "mosfet_idvg.csv").is_file()
    assert (tmp_path / "mosfet" / "mosfet_fields.vtu").is_file()
    plt_data = read_plt(tmp_path / "mosfet" / "mosfet_idvg.plt")
    assert "gate OuterVoltage" in plt_data and "drain TotalCurrent" in plt_data


def test_example_modify_existing_deck(tmp_path: Path) -> None:
    metrics = _run_example("modify_existing_deck.py", tmp_path / "mod")
    assert isinstance(metrics, dict)
    assert (tmp_path / "mod" / "modified_diode_iv.png").is_file()
    assert (tmp_path / "mod" / "modified_diode_iv.csv").is_file()
    assert (tmp_path / "mod" / "modified_diode_iv.plt").is_file()
    assert (tmp_path / "mod" / "modified_diode_fields.vtu").is_file()
