"""Run full 3D SimTCAD validation suite and generate 300-DPI IEEE figures in results/3d_validation/."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from simtcad.constants import MaterialParams
from simtcad.device.analytic import (
    extract_diode_ideality,
    extract_mosfet_metrics,
    shockley_diode_current,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.solver3d import DeviceSolver3D, SolverConfig3D
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d
from simtcad.geom.mesh3d import build_mosfet_3d, extrude_mesh_2d
from simtcad.viz.plotter3d import (
    export_3d_isosurface_html,
    plot_3d_slices,
    plot_3d_vs_2d_diode,
    plot_3d_vs_2d_mosfet,
    plot_narrow_width_vth,
)


def main() -> None:
    out_dir = Path("results/3d_validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    mat = MaterialParams()
    W_cm = 1.0e-4  # 1.0 um extruded width
    summary: dict = {}

    # --- (a1) & (b) 3D PN Diode extruded vs 2D solver & 1D Shockley ---
    m2d_d = build_pn_diode_2d(length_um=2.0, height_um=0.5, junction_um=1.0, Na=1e16, Nd=1e16, nx_half=25, ny=4, width_cm=1.0)
    m3d_d = extrude_mesh_2d(m2d_d, width_z_cm=W_cm, nz=4)
    va = np.linspace(0.0, 0.7, 15)
    t0 = time.perf_counter()
    r2d_d = DeviceSolver2D(m2d_d, mat, SolverConfig(mobility_model="constant")).sweep_bias("anode", va)
    t2d_d = time.perf_counter() - t0
    t0 = time.perf_counter()
    s3d_d = DeviceSolver3D(m3d_d, mat, SolverConfig3D(mobility_model="constant", linear_solver="auto"))
    r3d_d = s3d_d.sweep_bias("anode", va)
    t3d_d = time.perf_counter() - t0
    i2d_d = np.array([r.currents["anode"] for r in r2d_d])
    i3d_d = np.array([r.currents["anode"] / W_cm for r in r3d_d])
    i_sh = shockley_diode_current(va, Na=1e16, Nd=1e16, L_p=1.0e-4, L_n=1.0e-4, area_cm2=0.5e-4, mat=mat)
    m_fwd = va >= 0.2
    diode_max_err = float(np.max(np.abs(i3d_d[m_fwd] - i2d_d[m_fwd]) / np.maximum(np.abs(i2d_d[m_fwd]), 1e-30)))
    n_id_3d, i0_3d = extract_diode_ideality(va, np.abs(i3d_d), mat=mat)
    n_id_2d, _ = extract_diode_ideality(va, np.abs(i2d_d), mat=mat)
    fig1 = plot_3d_vs_2d_diode(va, i3d_d, i2d_d, i_sh, out_dir / "fig1_3d_vs_2d_diode.png")
    summary["pn_diode_3d_vs_2d"] = {
        "nodes_3d": m3d_d.n_nodes,
        "dof_3d": s3d_d.n_dof,
        "backend": s3d_d.linear_backend,
        "converged": all(r.converged for r in r3d_d),
        "max_rel_err_vs_2d": diode_max_err,
        "ideality_3d": n_id_3d,
        "ideality_2d": n_id_2d,
        "runtime_2d_s": round(t2d_d, 3),
        "runtime_3d_s": round(t3d_d, 3),
        "figure": str(fig1),
    }
    print("Diode 3D vs 2D:", summary["pn_diode_3d_vs_2d"], flush=True)

    # --- (a2) 3D MOSFET extruded vs 2D solver ---
    m2d_m = build_mosfet_2d(nx_sd=6, nx_ch=12, ny_si_surf=10, ny_si_bulk=5, ny_ox=3, workfunction_shift=-0.56, width_cm=1.0)
    m3d_m = extrude_mesh_2d(m2d_m, width_z_cm=W_cm, nz=4)
    vg = np.linspace(0.0, 2.0, 11)
    t0 = time.perf_counter()
    r2d_m = DeviceSolver2D(m2d_m, mat, SolverConfig(mobility_model="caughey_thomas")).sweep_bias("gate", vg, fixed_biases={"drain": 0.05})
    t2d_m = time.perf_counter() - t0
    t0 = time.perf_counter()
    s3d_m = DeviceSolver3D(m3d_m, mat, SolverConfig3D(mobility_model="caughey_thomas", linear_solver="auto"))
    r3d_m = s3d_m.sweep_bias("gate", vg, fixed_biases={"drain": 0.05})
    t3d_m = time.perf_counter() - t0
    id2d_m = np.array([abs(r.currents["drain"]) for r in r2d_m])
    id3d_m = np.array([abs(r.currents["drain"]) / W_cm for r in r3d_m])
    m_on = vg >= 0.5
    mos_max_err = float(np.max(np.abs(id3d_m[m_on] - id2d_m[m_on]) / np.maximum(id2d_m[m_on], 1e-30)))
    met2d = extract_mosfet_metrics(vg, id2d_m, 0.05, W_cm=1.0, L_cm=1e-4)
    met3d = extract_mosfet_metrics(vg, id3d_m * W_cm, 0.05, W_cm=W_cm, L_cm=1e-4)
    fig2 = plot_3d_vs_2d_mosfet(vg, id3d_m, id2d_m, out_dir / "fig2_3d_vs_2d_mosfet.png", vd=0.05)
    summary["mosfet_3d_vs_2d"] = {
        "nodes_3d": m3d_m.n_nodes,
        "dof_3d": s3d_m.n_dof,
        "backend": s3d_m.linear_backend,
        "converged": all(r.converged for r in r3d_m),
        "max_rel_err_vs_2d": mos_max_err,
        "vth_extrap_2d_V": round(met2d.vth_extrap, 5),
        "vth_extrap_3d_V": round(met3d.vth_extrap, 5),
        "ss_2d_mV_dec": round(met2d.ss_mv_dec, 2),
        "ss_3d_mV_dec": round(met3d.ss_mv_dec, 2),
        "runtime_2d_s": round(t2d_m, 3),
        "runtime_3d_s": round(t3d_m, 3),
        "figure": str(fig2),
    }
    print("MOSFET 3D vs 2D:", summary["mosfet_3d_vs_2d"], flush=True)

    # --- Iterative GMRES+ILU check on 3D MOSFET ---
    t0 = time.perf_counter()
    s3d_it = DeviceSolver3D(m3d_m, mat, SolverConfig3D(mobility_model="caughey_thomas", linear_solver="gmres_ilu"))
    r3d_it = s3d_it.sweep_bias("gate", [0.0, 0.5, 1.0, 1.5, 2.0], fixed_biases={"drain": 0.05})
    t_it = time.perf_counter() - t0
    id_it = abs(r3d_it[-1].currents["drain"]) / W_cm
    summary["mosfet_3d_gmres_ilu"] = {
        "nodes_3d": m3d_m.n_nodes,
        "dof_3d": s3d_it.n_dof,
        "converged": all(r.converged for r in r3d_it),
        "rel_err_at_2V_vs_2d": float(abs(id_it - id2d_m[-1]) / id2d_m[-1]),
        "runtime_s": round(t_it, 3),
    }
    print("MOSFET 3D GMRES+ILU:", summary["mosfet_3d_gmres_ilu"], flush=True)

    # --- (c) Narrow-Width 3D MOSFET: Planar NWE (+1/W) & Recessed STI INWE ---
    widths = np.array([2.0, 0.8, 0.4, 0.2])
    vg_nw = np.linspace(0.0, 1.6, 11)
    vth_planar = []
    vth_sti = []
    planar_curves: dict[float, np.ndarray] = {}
    nw_rows = []
    slice_result = None

    for w_um in widths:
        # Planar lateral depletion isolation (Normal NWE: +Delta Vth ~ 1/W)
        m_pl = build_mosfet_3d(
            L_gate_um=1.0, L_sd_um=0.4, H_si_um=0.6, W_um=float(w_um), t_ox_nm=15.0,
            Na_sub=1.0e17, Nd_sd=1.0e19, workfunction_shift=-0.56,
            nx_sd=5, nx_ch=10, ny_si_surf=8, ny_si_bulk=4, ny_ox=3,
            nz_active=6, W_fox_side_um=0.25, fox_recess_um=0.0, gate_overhang_um=0.0, nz_fox=3,
        )
        t0 = time.perf_counter()
        s_pl = DeviceSolver3D(m_pl, mat, SolverConfig3D(mobility_model="caughey_thomas"))
        r_pl = s_pl.sweep_bias("gate", vg_nw, fixed_biases={"drain": 0.05})
        dt_pl = time.perf_counter() - t0
        id_pl = np.array([abs(r.currents["drain"]) for r in r_pl])
        met_pl = extract_mosfet_metrics(vg_nw, id_pl, 0.05, W_cm=float(w_um) * 1e-4, L_cm=1e-4)
        vth_planar.append(met_pl.vth_extrap)
        planar_curves[float(w_um)] = id_pl / (float(w_um) * 1e-4)

        # Recessed STI with gate overhang (Inverse NWE: -Delta Vth due to corner field crowding)
        m_sti = build_mosfet_3d(
            L_gate_um=1.0, L_sd_um=0.4, H_si_um=0.6, W_um=float(w_um), t_ox_nm=15.0,
            Na_sub=1.0e17, Nd_sd=1.0e19, workfunction_shift=-0.56,
            nx_sd=5, nx_ch=10, ny_si_surf=8, ny_si_bulk=4, ny_ox=3,
            nz_active=6, W_fox_side_um=0.25, fox_recess_um=0.05, gate_overhang_um=0.10, nz_fox=3,
        )
        t0 = time.perf_counter()
        s_sti = DeviceSolver3D(m_sti, mat, SolverConfig3D(mobility_model="caughey_thomas"))
        r_sti = s_sti.sweep_bias("gate", vg_nw, fixed_biases={"drain": 0.05})
        dt_sti = time.perf_counter() - t0
        id_sti = np.array([abs(r.currents["drain"]) for r in r_sti])
        met_sti = extract_mosfet_metrics(vg_nw, id_sti, 0.05, W_cm=float(w_um) * 1e-4, L_cm=1e-4)
        vth_sti.append(met_sti.vth_extrap)

        if abs(w_um - 0.4) < 1e-6:
            slice_result = r_pl[-1]

        row = {
            "W_um": float(w_um),
            "nodes": m_pl.n_nodes,
            "dof_planar": s_pl.n_dof,
            "vth_planar_V": round(met_pl.vth_extrap, 4),
            "vth_sti_V": round(met_sti.vth_extrap, 4),
            "ss_planar_mV_dec": round(met_pl.ss_mv_dec, 1),
            "ss_sti_mV_dec": round(met_sti.ss_mv_dec, 1),
            "runtime_planar_s": round(dt_pl, 2),
            "runtime_sti_s": round(dt_sti, 2),
            "converged": all(r.converged for r in r_pl) and all(r.converged for r in r_sti),
        }
        nw_rows.append(row)
        print("Narrow-width:", row, flush=True)

    vth_pl_arr = np.array(vth_planar)
    vth_sti_arr = np.array(vth_sti)
    fig3 = plot_narrow_width_vth(widths, vth_pl_arr, vth_sti_arr, vg_nw, planar_curves, out_dir / "fig3_narrow_width_vth.png")
    fig4 = plot_3d_slices(slice_result, out_dir / "fig4_mosfet_3d_slices.png", field="psi")
    fig5 = plot_3d_slices(slice_result, out_dir / "fig5_mosfet_3d_electron_slices.png", field="log_n")
    iso_html = export_3d_isosurface_html(slice_result, out_dir / "mosfet_3d_psi_isosurface.html", field="psi")

    summary["narrow_width_mosfet"] = {
        "rows": nw_rows,
        "delta_vth_planar_0p2_vs_2p0_mV": round(float((vth_pl_arr[-1] - vth_pl_arr[0]) * 1e3), 2),
        "delta_vth_sti_0p2_vs_2p0_mV": round(float((vth_sti_arr[-1] - vth_sti_arr[0]) * 1e3), 2),
        "figures": [str(fig3), str(fig4), str(fig5)],
        "plotly_isosurface_html": str(iso_html) if iso_html else None,
    }

    (out_dir / "validation_3d_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved results/3d_validation/validation_3d_summary.json", flush=True)


if __name__ == "__main__":
    main()
