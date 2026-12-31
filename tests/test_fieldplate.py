"""Smoke tests for GaN HEMT passivation / field-plate geometry (Phase 3-A)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from simtcad.geom.fieldplate import (
    REGION_METAL,
    REGION_PASSIVATION,
    FieldPlateSpec,
    GeometrySpec,
    PassivationSpec,
    apply_gan_geometry,
    load_structure_with_geometry,
    make_solver,
)
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d


def _base():
    return build_gan_hemt_dmode_2d(L_gd_um=3.0)


def _fp_spec(length_um: float = 1.0, t_pass_nm: float = 100.0) -> GeometrySpec:
    return GeometrySpec(
        passivations=[PassivationSpec("SiN", t_pass_nm)],
        field_plates=[FieldPlateSpec("gfp", "gate", length_um, t_pass_nm, 100.0)],
    )


def test_passivation_and_gate_field_plate_mesh() -> None:
    base = _base()
    mesh, info = apply_gan_geometry(base, _fp_spec(1.0))
    assert mesh.nx * mesh.ny > base.nx * base.ny
    assert np.any(mesh.cell_region == REGION_PASSIVATION)
    assert np.any(mesh.cell_region == REGION_METAL)
    p = info["plates"]["gfp"]
    assert p["connect"] == "gate"
    assert p["x_end_um"] - p["x_start_um"] == pytest.approx(1.0, abs=1e-9)
    # plate metal nodes are part of the gate contact
    assert mesh.contacts["gate"].node_indices.size > base.contacts["gate"].node_indices.size


def test_field_plate_nodes_are_metal_at_gate_potential() -> None:
    mesh, info = apply_gan_geometry(_base(), _fp_spec(1.0))
    solver = make_solver(mesh)
    solver.solve_equilibrium()
    solver.sweep_bias("gate", [-2.0, -4.0, -6.0], fixed_biases={"drain": 0.1})
    res = solver.sweep_bias("drain", [1.0, 3.0, 5.0], fixed_biases={"gate": -6.0})[-1]
    assert res.converged
    g = mesh.contacts["gate"].node_indices
    psi_g = res.psi.ravel()[g]
    assert np.ptp(psi_g) < 1e-9
    # nodes inside the plate metal rectangle are gate nodes
    p = info["plates"]["gfp"]
    y_surf = float(_base().y[-1])
    X, Y = np.meshgrid(mesh.x, mesh.y)
    inside = (
        (X > p["x_start_um"] * 1e-4 + 1e-9)
        & (X < p["x_end_um"] * 1e-4 - 1e-9)
        & (Y > y_surf + p["dielectric_nm"] * 1e-7 + 1e-9)
        & (Y < y_surf + (p["dielectric_nm"] + p["thickness_nm"]) * 1e-7 - 1e-9)
    ).ravel()
    assert inside.sum() > 0
    assert np.isin(np.where(inside)[0], g).all()


def test_on_state_current_unchanged_by_field_plate() -> None:
    base = _base()
    s0 = make_solver(base)
    s0.solve_equilibrium()
    r0 = s0.solve_bias({"drain": 0.1, "gate": 0.0})
    mesh, _ = apply_gan_geometry(base, _fp_spec(1.0))
    s1 = make_solver(mesh)
    s1.solve_equilibrium()
    r1 = s1.solve_bias({"drain": 0.1, "gate": 0.0})
    assert r0.converged and r1.converged
    id0, id1 = r0.currents["drain"], r1.currents["drain"]
    assert abs(id1 - id0) / abs(id0) < 0.03
    assert abs(r1.currents["source"] + id1) / abs(id1) < 1e-6


def test_source_field_plate_equipotential(tmp_path: Path) -> None:
    spec = GeometrySpec(
        passivations=[PassivationSpec("SiN", 100.0)],
        field_plates=[FieldPlateSpec("sfp", "source", 1.0, 200.0, 100.0, x_end_um=3.0)],
    )
    mesh, _ = apply_gan_geometry(_base(), spec)
    solver = make_solver(mesh)
    solver.solve_equilibrium()
    solver.sweep_bias("gate", [-2.0, -4.0, -6.0], fixed_biases={"drain": 0.1})
    res = solver.sweep_bias("drain", [1.0, 3.0, 5.0], fixed_biases={"gate": -6.0})[-1]
    assert res.converged
    psi_s = res.psi.ravel()[mesh.contacts["source"].node_indices]
    assert np.ptp(psi_s) < 1e-9


def test_geometry_deck_lines(tmp_path: Path) -> None:
    deck = tmp_path / "fp.ots"
    deck.write_text(
        'region "gan_buffer" material="GaN" thickness_nm=800.0 L_g_um=1.0 L_sg_um=0.8 L_gd_um=3.0\n'
        'region "algan_barrier" material="Al0.25Ga0.75N" thickness_nm=22.0 al_fraction=0.25\n'
        'contact "gate" kind="schottky" edge="top_center" workfunction_eV=5.15\n'
        'passivation "sin" material="SiN" thickness_nm=100\n'
        'field_plate "gfp" connect=gate length_um=1.5 dielectric_nm=100 thickness_nm=100\n'
        "geometry edge_refine_nm=10\n",
        encoding="utf-8",
    )
    sdeck, geom = load_structure_with_geometry(str(deck))
    assert len(sdeck.regions) == 2
    assert geom.passivations[0].thickness_nm == 100.0
    assert geom.field_plates[0].length_um == 1.5
    assert geom.edge_refine_nm == 10.0
