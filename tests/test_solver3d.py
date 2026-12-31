"""Unit and validation tests for SimTCAD 3D FVM Poisson + Drift-Diffusion solver."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from simtcad.constants import MaterialParams
from simtcad.deck.parser import DeckParseError, parse_structure_deck
from simtcad.device.analytic import extract_diode_ideality, extract_mosfet_metrics
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.solver3d import DeviceSolver3D, SolverConfig3D
from simtcad.flow import run_deck_file
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d
from simtcad.geom.mesh3d import (
    build_axis_with_refinements,
    build_mosfet_3d,
    build_pn_diode_3d,
    extrude_mesh_2d,
)
from simtcad.viz.plotter3d import export_3d_isosurface_html, plot_3d_slices


def test_mesh3d_control_volumes_and_refinements():
    axis = build_axis_with_refinements(0.0, 2.0, base_n=5, refinements=[(0.8, 1.2, 0.1), (0.5, 0.5, 0.05)])
    assert axis[0] == pytest.approx(0.0)
    assert axis[-1] == pytest.approx(2.0)
    assert np.all(np.diff(axis) > 0.0)
    assert np.min(np.diff(axis)) <= 0.1001

    m = build_pn_diode_3d(length_um=2.0, height_um=0.5, width_um=1.0, nx_half=10, ny=3, nz=3)
    expected_vol = (2.0e-4) * (0.5e-4) * (1.0e-4)
    assert np.sum(m.total_control_volume()) == pytest.approx(expected_vol, rel=1e-12)
    assert np.sum(m.silicon_control_volume()) == pytest.approx(expected_vol, rel=1e-12)


def test_pn_diode_3d_matches_2d_and_analytic():
    mat = MaterialParams()
    W_cm = 1.0e-4
    m2d = build_pn_diode_2d(nx_half=20, ny=3, width_cm=1.0)
    m3d = extrude_mesh_2d(m2d, width_z_cm=W_cm, nz=3)
    va = np.linspace(0.0, 0.65, 8)

    r2d = DeviceSolver2D(m2d, mat, SolverConfig(mobility_model="constant")).sweep_bias("anode", va)
    r3d = DeviceSolver3D(m3d, mat, SolverConfig3D(mobility_model="constant")).sweep_bias("anode", va)

    assert all(r.converged for r in r3d)
    i2d = np.array([r.currents["anode"] for r in r2d])
    i3d_w = np.array([r.currents["anode"] / W_cm for r in r3d])
    fwd = va >= 0.2
    rel_err = np.max(np.abs(i3d_w[fwd] - i2d[fwd]) / np.maximum(np.abs(i2d[fwd]), 1e-30))
    assert rel_err < 1e-2

    n_id, _ = extract_diode_ideality(va, np.abs(i3d_w), mat=mat)
    assert 1.0 <= n_id <= 1.25


def test_mosfet_3d_extruded_matches_2d():
    mat = MaterialParams()
    W_cm = 1.0e-4
    m2d = build_mosfet_2d(
        nx_sd=5, nx_ch=10, ny_si_surf=8, ny_si_bulk=4, ny_ox=3,
        workfunction_shift=-0.56, width_cm=1.0,
    )
    m3d = extrude_mesh_2d(m2d, width_z_cm=W_cm, nz=3)
    vg = np.linspace(0.0, 1.8, 7)

    r2d = DeviceSolver2D(m2d, mat, SolverConfig(mobility_model="caughey_thomas")).sweep_bias(
        "gate", vg, fixed_biases={"drain": 0.05}
    )
    r3d = DeviceSolver3D(m3d, mat, SolverConfig3D(mobility_model="caughey_thomas")).sweep_bias(
        "gate", vg, fixed_biases={"drain": 0.05}
    )

    assert all(r.converged for r in r3d)
    id2d = np.array([abs(r.currents["drain"]) for r in r2d])
    id3d_w = np.array([abs(r.currents["drain"]) / W_cm for r in r3d])
    on = vg >= 0.6
    rel_err = np.max(np.abs(id3d_w[on] - id2d[on]) / np.maximum(id2d[on], 1e-30))
    assert rel_err < 1e-2


def test_solver3d_gmres_ilu_iterative_backend():
    mat = MaterialParams()
    W_cm = 1.0e-4
    m2d = build_pn_diode_2d(nx_half=14, ny=3, width_cm=1.0)
    m3d = extrude_mesh_2d(m2d, width_z_cm=W_cm, nz=3)
    va = [0.0, 0.3, 0.6]

    r_dir = DeviceSolver3D(m3d, mat, SolverConfig3D(mobility_model="constant", linear_solver="superlu")).sweep_bias("anode", va)
    r_it = DeviceSolver3D(m3d, mat, SolverConfig3D(mobility_model="constant", linear_solver="gmres_ilu")).sweep_bias("anode", va)

    assert all(r.converged for r in r_it)
    assert r_it[-1].currents["anode"] == pytest.approx(r_dir[-1].currents["anode"], rel=1e-4)


def test_narrow_width_mosfet_vth_shift(tmp_path: Path):
    mat = MaterialParams()
    vg = np.linspace(0.0, 1.5, 7)
    vths = []
    last_res = None
    for w_um in (1.5, 0.25):
        m = build_mosfet_3d(
            L_gate_um=1.0, L_sd_um=0.4, H_si_um=0.6, W_um=w_um, t_ox_nm=15.0,
            Na_sub=1.0e17, Nd_sd=1.0e19, workfunction_shift=-0.56,
            nx_sd=4, nx_ch=8, ny_si_surf=7, ny_si_bulk=3, ny_ox=2,
            nz_active=4, W_fox_side_um=0.25, fox_recess_um=0.0, gate_overhang_um=0.0, nz_fox=2,
        )
        res = DeviceSolver3D(m, mat, SolverConfig3D(mobility_model="caughey_thomas")).sweep_bias(
            "gate", vg, fixed_biases={"drain": 0.05}
        )
        assert all(r.converged for r in res)
        id_arr = np.array([abs(r.currents["drain"]) for r in res])
        met = extract_mosfet_metrics(vg, id_arr, 0.05, W_cm=w_um * 1e-4, L_cm=1.0e-4)
        vths.append(met.vth_extrap)
        last_res = res[-1]

    # Planar lateral depletion causes positive narrow-width Vth shift (Vth(0.25um) > Vth(1.5um))
    assert vths[1] > vths[0] + 0.02

    # Verify 3D slice plot and optional Plotly export
    slice_png = plot_3d_slices(last_res, tmp_path / "slices.png", field="psi")
    assert slice_png.exists() and slice_png.stat().st_size > 1000
    # export_3d_isosurface_html returns Path if plotly is installed else None
    iso = export_3d_isosurface_html(last_res, tmp_path / "iso.html", field="psi")
    assert iso is None or iso.exists()


def test_dim3_structure_parser_and_deck_run(tmp_path: Path):
    sdeck = parse_structure_deck("dim 3\nregion \"sub\" material=\"Silicon\" box=(0, 0, 0, 2, 0.8, 1)\n")
    assert sdeck.dim == 3
    assert len(sdeck.regions) == 1 and len(sdeck.regions[0]["box"]) == 6

    with pytest.raises(DeckParseError):
        parse_structure_deck("dim 4\n")

    deck_path = Path(__file__).resolve().parents[1] / "decks" / "mosfet_3d.otd"
    out = run_deck_file(deck_path, output_root=tmp_path)
    assert len(out.nodes) == 1
    node = out.nodes[0]
    assert node.converged
    assert node.mesh_stats["dim"] == 3
    assert node.mesh_stats["nz"] >= 2
    assert Path(node.csv_path).exists()
    assert Path(node.fields_path).exists()
    assert 0.3 < node.metrics["vth_extrap_V"] < 1.2
