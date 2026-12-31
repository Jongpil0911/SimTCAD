"""Tests for Octave-style deck compatibility: direct run, parser/mapping fixes, REPL/Session, and exporters."""

from __future__ import annotations

import io
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from simtcad.cli import main as cli_main
from simtcad.compat import (
    SimTCADShell,
    Session,
    detect_deck_kind,
    export_csv,
    export_iv_plt_from_csv,
    export_plt,
    export_vtk,
    load_deck,
    read_plt,
)
from simtcad.flow import run_deck_file
from simtcad.triage.deck_device import parse_device_deck

FIXTURES = Path(__file__).parent / "fixtures" / "triage"
DECKS = Path(__file__).resolve().parent.parent / "decks"


def test_parser_nested_mobility_and_bgn_and_plot() -> None:
    text = """
    Electrode { { Name="source" Voltage=0 } { Name="drain" Voltage=0 } { Name="gate" Voltage=0 } { Name="bulk" Voltage=0 } }
    Physics {
      Mobility ( DopingDependence(Masetti) Enormal HighFieldSaturation(GradQuasiFermi) )
      EffectiveIntrinsicDensity ( OldSlotboom )
      Recombination ( SRH Auger )
    }
    Plot { eDensity hDensity ElectricField }
    Solve {
      Quasistationary ( InitialStep=0.02 MaxStep=0.1 MinStep=1e-5 Goal { Name="gate" Voltage=1.5 } ) { Coupled { Poisson Electron Hole } }
    }
    """
    f = parse_device_deck(text)
    assert "mobility.doping_dependence" in f.physics
    assert "mobility.enormal" in f.physics
    assert "mobility.high_field_saturation" in f.physics
    assert "mobility.gradquasifermi" not in f.physics
    assert "bgn.slotboom" in f.physics
    assert len(f.ramps) == 1
    assert f.ramps[0].initial_step == pytest.approx(0.02)
    assert f.ramps[0].max_step == pytest.approx(0.1)
    assert f.ramps[0].min_step == pytest.approx(1e-5)


def test_detect_and_load_structure_extraction() -> None:
    diode = FIXTURES / "si_diode" / "Diode_des.cmd"
    assert detect_deck_kind(diode) == "external_device"
    loaded = load_deck(diode)
    assert loaded.device_type == "pn_diode"
    assert loaded.params["Va"] == "0.7"
    assert loaded.notes == []  # Na, Nd, L extracted from sde_dvs.cmd

    gan = FIXTURES / "gan_hemt" / "H_IdVg_des.cmd"
    gan_loaded = load_deck(gan)
    assert gan_loaded.toml_text is not None
    assert "t_barrier_nm = 22.0" in gan_loaded.toml_text
    assert "gate_workfunction_eV = 5.15" in gan_loaded.toml_text


def test_direct_run_cmd_and_otp_with_exports(tmp_path: Path) -> None:
    diode = FIXTURES / "si_diode" / "Diode_des.cmd"
    res = run_deck_file(diode, output_root=tmp_path, params={"Va": "0.6"}, export_plt=True, export_vtk=True)
    assert len(res.nodes) == 1
    n0 = res.nodes[0]
    assert n0.converged
    plt_file = Path(n0.csv_path).with_suffix(".plt")
    vtu_file = Path(n0.fields_path).with_suffix(".vtu")
    assert plt_file.is_file()
    assert vtu_file.is_file()
    vtu_root = ET.parse(vtu_file).getroot()
    da_names = [da.attrib.get("Name") for da in vtu_root.findall(".//PointData/DataArray")]
    assert "psi" in da_names and "n" in da_names
    plt_data = read_plt(plt_file)
    assert "anode OuterVoltage" in plt_data
    assert "anode TotalCurrent" in plt_data
    assert len(plt_data["anode OuterVoltage"]) == len(n0.bias_values)

    # Process .cmd and native .otp direct execution
    proc_cmd = run_deck_file(FIXTURES / "nmos_process" / "nmos_fps.cmd", output_root=tmp_path)
    assert proc_cmd.nodes[0].converged
    assert Path(proc_cmd.nodes[0].csv_path).is_file()

    proc_otp = run_deck_file(DECKS / "nmos_process.otp", output_root=tmp_path)
    assert proc_otp.nodes[0].converged
    assert Path(proc_otp.nodes[0].csv_path).is_file()


def test_exporters_plt_and_vtk_2d_3d(tmp_path: Path) -> None:
    # PLT round-trip
    plt_path = tmp_path / "curve.plt"
    v = np.linspace(0.0, 1.0, 6)
    i = 1e-12 * np.exp(v / 0.05)
    export_plt(plt_path, {"gate OuterVoltage": v, "drain TotalCurrent": i})
    back = read_plt(plt_path)
    assert np.allclose(back["gate OuterVoltage"], v)
    assert np.allclose(back["drain TotalCurrent"], i, rtol=1e-6)

    # CSV -> PLT with fixed bias
    csv_path = tmp_path / "iv.csv"
    export_csv(csv_path, {"V_gate": v, "I_drain": i})
    plt2 = export_iv_plt_from_csv(csv_path, tmp_path / "iv.plt", fixed_biases={"drain": 0.05})
    back2 = read_plt(plt2)
    assert np.allclose(back2["drain OuterVoltage"], 0.05)

    # VTK XML (.vtu) 2D + legacy .vtk 2D
    x = np.linspace(0.0, 1e-4, 4)
    y = np.linspace(0.0, 0.5e-4, 3)
    psi2d = np.arange(12, dtype=float).reshape(4, 3)
    vtu2d = export_vtk(tmp_path / "f2d.vtu", {"x": x, "y": y, "psi": psi2d})
    root = ET.parse(vtu2d).getroot()
    assert root.tag == "VTKFile"
    piece = root.find(".//Piece")
    assert piece is not None
    assert piece.attrib["NumberOfPoints"] == "12"
    assert piece.attrib["NumberOfCells"] == "6"

    vtk2d = export_vtk(tmp_path / "f2d.vtk", {"x": x, "y": y, "psi": psi2d})
    vtk_txt = vtk2d.read_text(encoding="utf-8")
    assert "DATASET RECTILINEAR_GRID" in vtk_txt
    assert "DIMENSIONS 4 3 1" in vtk_txt

    # VTK XML (.vtu) 3D
    z = np.linspace(0.0, 1e-4, 2)
    psi3d = np.arange(24, dtype=float).reshape(4, 3, 2)
    vtu3d = export_vtk(tmp_path / "f3d.vtu", {"x": x, "y": y, "z": z, "psi": psi3d})
    piece3 = ET.parse(vtu3d).getroot().find(".//Piece")
    assert piece3 is not None
    assert piece3.attrib["NumberOfPoints"] == "24"
    assert piece3.attrib["NumberOfCells"] == "6"


def test_session_and_repl_workflow(tmp_path: Path) -> None:
    diode = FIXTURES / "si_diode" / "Diode_des.cmd"
    s = Session(output_root=tmp_path / "sess")
    s.load(diode)
    s.set("Va", 0.55)
    s.set("device.Na", 2e16)
    res = s.solve()
    assert res.nodes[0].converged
    info = s.info()
    assert info["loaded"] is True
    assert info["last_run"]["converged"] is True

    # Sweep + plot PNG + plot Plotly HTML + field plot + export
    s.sweep("anode", 0.0, 0.5, steps=6)
    png_path, _ = s.plot("iv", out=tmp_path / "iv.png", logy=True)
    pytest.importorskip("plotly", reason="interactive Plotly HTML output requires the optional plotly package")
    html_path, _ = s.plot("iv", out=tmp_path / "iv.html", logy=True)
    fld_path, _ = s.plot("field:psi", out=tmp_path / "psi.png")
    assert png_path.is_file() and png_path.stat().st_size > 1000
    assert html_path.is_file() and "plotly" in html_path.read_text(encoding="utf-8").lower()
    assert fld_path.is_file() and fld_path.stat().st_size > 1000

    plt_out = s.export(tmp_path / "out.plt")
    vtu_out = s.export(tmp_path / "out.vtu")
    csv_out = s.export(tmp_path / "out.csv")
    assert plt_out.is_file() and vtu_out.is_file() and csv_out.is_file()

    # REPL non-interactive script
    buf = io.StringIO()
    sh = SimTCADShell(session=Session(output_root=tmp_path / "repl"), stdout=buf)
    sh.run_script(
        f"load {diode}; set Va 0.5; vars; solve; plot iv --out {tmp_path / 'repl.png'}; "
        f"export {tmp_path / 'repl.plt'}; quit"
    )
    out_text = buf.getvalue()
    assert "Loaded" in out_text
    assert "Solved" in out_text
    assert (tmp_path / "repl.png").is_file()
    assert (tmp_path / "repl.plt").is_file()


def test_cli_shell_and_export(tmp_path: Path) -> None:
    diode = FIXTURES / "si_diode" / "Diode_des.cmd"
    rc = cli_main([
        "shell",
        str(diode),
        "-o", str(tmp_path / "cli_sh"),
        "-c", f"set Va 0.5; solve; export {tmp_path / 'cli.csv'}; export {tmp_path / 'cli.vtu'}",
    ])
    assert rc == 0
    assert (tmp_path / "cli.csv").is_file()
    assert (tmp_path / "cli.vtu").is_file()

    rc2 = cli_main(["export", str(tmp_path / "cli.csv"), str(tmp_path / "cli_converted.plt")])
    assert rc2 == 0
    assert (tmp_path / "cli_converted.plt").is_file()
