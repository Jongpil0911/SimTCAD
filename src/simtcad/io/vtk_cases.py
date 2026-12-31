"""Built-in validation cases exported to VTK for 3D visualization.

The cases reproduce the setups of scripts/run_3d_validation.py (3D diode,
extruded 3D MOSFET, narrow-width 3D MOSFET with STI) and the 2D MOSFET field
map of scripts/run_validation.py (fig5_mosfet_2d_fields).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from simtcad.constants import MaterialParams
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.solver3d import DeviceSolver3D, SolverConfig3D
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d
from simtcad.geom.mesh3d import build_mosfet_3d, extrude_mesh_2d
from simtcad.io.vtk_export import export_vtk

W_CM = 1.0e-4  # 1.0 um extruded width used by the 3D validation


def case_diode3d():
    """3D PN diode (2D diode extruded by 1 um) at Va = 0.6 V."""
    m2d = build_pn_diode_2d(length_um=2.0, height_um=0.5, junction_um=1.0, Na=1e16, Nd=1e16,
                            nx_half=25, ny=4, width_cm=1.0)
    m3d = extrude_mesh_2d(m2d, width_z_cm=W_CM, nz=4)
    s = DeviceSolver3D(m3d, MaterialParams(), SolverConfig3D(mobility_model="constant", linear_solver="auto"))
    s.solve_equilibrium()
    results = s.sweep_bias("anode", np.linspace(0.0, 0.7, 15))
    return min(results, key=lambda r: abs(r.biases["anode"] - 0.6))  # Va = 0.6 V


def case_mosfet3d():
    """Extruded 3D n-MOSFET at Vg = 2.0 V, Vd = 0.05 V."""
    m2d = build_mosfet_2d(nx_sd=6, nx_ch=12, ny_si_surf=10, ny_si_bulk=5, ny_ox=3,
                          workfunction_shift=-0.56, width_cm=1.0)
    m3d = extrude_mesh_2d(m2d, width_z_cm=W_CM, nz=4)
    s = DeviceSolver3D(m3d, MaterialParams(), SolverConfig3D(mobility_model="caughey_thomas", linear_solver="auto"))
    s.solve_equilibrium()
    results = s.sweep_bias("gate", np.linspace(0.0, 2.0, 11), fixed_biases={"drain": 0.05})
    return results[-1]


def case_mosfet3d_narrow():
    """Narrow-width 3D n-MOSFET (W = 0.4 um) with recessed STI and gate overhang, Vg = 1.6 V, Vd = 0.05 V."""
    m = build_mosfet_3d(
        L_gate_um=1.0, L_sd_um=0.4, H_si_um=0.6, W_um=0.4, t_ox_nm=15.0,
        Na_sub=1.0e17, Nd_sd=1.0e19, workfunction_shift=-0.56,
        nx_sd=5, nx_ch=10, ny_si_surf=8, ny_si_bulk=4, ny_ox=3,
        nz_active=6, W_fox_side_um=0.25, fox_recess_um=0.05, gate_overhang_um=0.10, nz_fox=3,
    )
    s = DeviceSolver3D(m, MaterialParams(), SolverConfig3D(mobility_model="caughey_thomas"))
    s.solve_equilibrium()
    results = s.sweep_bias("gate", np.linspace(0.0, 1.6, 11), fixed_biases={"drain": 0.05})
    return results[-1]


def case_mosfet2d():
    """2D n-MOSFET of fig5_mosfet_2d_fields at Vg = 2.0 V, Vd = 1.5 V."""
    mesh = build_mosfet_2d(
        L_gate_um=1.0, L_sd_um=0.5, H_si_um=0.8, t_ox_nm=15.0, xj_um=0.15,
        Na_sub=1e17, Nd_sd=1e19, workfunction_shift=-0.56,
        nx_sd=10, nx_ch=24, ny_si_surf=14, ny_si_bulk=8, ny_ox=4,
    )
    s = DeviceSolver2D(mesh, MaterialParams(), SolverConfig(mobility_model="constant", enable_srh=True))
    s.solve_equilibrium()
    s.solve_bias({"drain": 0.05})
    s.sweep_bias("gate", np.linspace(0.0, 2.0, 21), fixed_biases={"drain": 0.05})
    last = None
    for vg_val in (1.0, 1.5, 2.0):
        s.solve_equilibrium()
        for v_step in np.linspace(0.0, vg_val, 6)[1:]:
            s.solve_bias({"gate": float(v_step), "drain": 0.0})
        res_vd = s.sweep_bias("drain", np.linspace(0.0, 1.5, 16), fixed_biases={"gate": vg_val})
        last = res_vd[-1]
    return last


CASES = {
    "diode3d": case_diode3d,
    "mosfet3d": case_mosfet3d,
    "mosfet3d_narrow": case_mosfet3d_narrow,
    "mosfet2d": case_mosfet2d,
}


def run_case(name: str, out_dir: str | Path, fmt: str = "vtu") -> list[Path]:
    """Solve a built-in case and write VTK files; returns the written paths."""
    if name not in CASES:
        raise ValueError(f"Unknown case {name!r}; expected one of {sorted(CASES)}")
    out = Path(out_dir)
    res = CASES[name]()
    written = [export_vtk(res, out / f"{name}.{fmt}"),
               export_vtk(res, out / f"{name}.{'vts' if fmt == 'vtu' else 'vtu'}")]
    if name == "mosfet2d":
        written.append(export_vtk(res, out / f"mosfet2d_extruded.{fmt}", extrude_um=1.0, extrude_layers=4))
        written.append(export_vtk(res, out / "mosfet2d_extruded.vts", extrude_um=1.0, extrude_layers=4))
    return written
