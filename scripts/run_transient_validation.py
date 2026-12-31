"""Run transient, SRH trap dynamics, and AC small-signal validation suite for SimTCAD.

Generates 300 DPI SciencePlots ['science', 'ieee'] figures and validation_summary.json
under results/transient_validation/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfinv

from simtcad.constants import MaterialParams
from simtcad.device.ac import ACSolver2D, analytic_mosc_cv, build_mos_capacitor_2d
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.transient import (
    RampWaveform,
    TransientConfig,
    TransientSolver2D,
    TrapSpec,
)
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d
from simtcad.viz.plotter import apply_ieee_style


OUT_DIR = Path("results/transient_validation")


def run_diode_reverse_recovery() -> dict:
    """Validate p+-n diode turn-off reverse recovery vs Kingston (1954) storage time."""
    mesh = build_pn_diode_2d(
        length_um=40.0, height_um=0.5, junction_um=4.0,
        Na=1.0e18, Nd=2.0e15, nx_half=45, ny=3,
    )
    mat = MaterialParams(tau_n=5.0e-8, tau_p=5.0e-8, mu_n0=1000.0, mu_p0=400.0)
    s0 = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="constant", enable_srh=True))
    s0.solve_equilibrium()
    for v in np.linspace(0.1, 0.72, 8):
        res_f = s0.solve_bias({"anode": float(v), "cathode": 0.0})
    I_F = res_f.currents["anode"]

    vr_list = [0.55, 0.50, 0.40]
    curves = {}
    summary_rows = []
    t_sw = 2.0e-10

    for vr in vr_list:
        s = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="constant", enable_srh=True))
        s.psi, s.n, s.p, s._initialized = s0.psi.copy(), s0.n.copy(), s0.p.copy(), True
        wf = RampWaveform(v_start=0.72, v_end=vr, t_start=0.0, t_end=t_sw)
        cfg = TransientConfig(
            method="tr_bdf2", t_start=0.0, t_end=1.2e-7,
            dt_init=2.0e-11, dt_max=2.0e-9, rtol=1.0e-3,
        )
        res = TransientSolver2D(s, config=cfg).run({"anode": wf, "cathode": 0.0}, initialize_dc=False)
        I_a, t = res.currents["anode"], res.t

        post = t >= t_sw + 2.0e-10
        i_min_idx = int(np.argmin(I_a[post])) + int(np.argmax(post))
        I_R_peak = -I_a[i_min_idx]
        idx_50 = np.where((t > t[i_min_idx]) & (-I_a < 0.5 * I_R_peak))[0]
        t_50 = float(t[idx_50[0]] - t_sw) if len(idx_50) > 0 else float("nan")

        plat = (t >= t_sw) & (t <= t_sw + t_50)
        I_R_avg = -float(np.trapezoid(I_a[plat], t[plat]) / max(t[plat][-1] - t[plat][0], 1e-30))
        t_s_kingston = float(mat.tau_p * (erfinv(I_F / (I_F + I_R_avg)) ** 2))
        ratio = I_R_avg / I_F

        curves[vr] = (t, I_a, ratio, t_50, t_s_kingston)
        summary_rows.append({
            "V_R_V": vr,
            "I_F_A_cm": float(I_F),
            "I_R_avg_A_cm": I_R_avg,
            "I_R_over_I_F": float(ratio),
            "t_50_ns": t_50 * 1e9,
            "t_s_kingston_ns": t_s_kingston * 1e9,
            "converged": res.converged,
        })

    s_b1 = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="constant", enable_srh=True))
    s_b1.psi, s_b1.n, s_b1.p, s_b1._initialized = s0.psi.copy(), s0.n.copy(), s0.p.copy(), True
    res_b1 = TransientSolver2D(
        s_b1,
        config=TransientConfig(
            method="bdf1", t_start=0.0, t_end=1.2e-7,
            dt_init=2.0e-11, dt_max=2.0e-9, rtol=1.0e-3,
        ),
    ).run({"anode": RampWaveform(0.72, 0.55, 0.0, t_sw), "cathode": 0.0}, initialize_dc=False)

    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

    for vr in vr_list:
        t, I_a, ratio, _, _ = curves[vr]
        ax1.plot(t * 1e9, I_a * 1e3, label=rf"$I_R/I_F={ratio:.2f}$ (TR-BDF2)")
    ax1.plot(res_b1.t * 1e9, res_b1.currents["anode"] * 1e3, "--", alpha=0.8, label="BDF1 ($V_R=0.55$ V)")
    ax1.axhline(0.0, color="k", lw=0.6, ls=":")
    ax1.set_xlim(0, 60)
    ax1.set_xlabel("Time (ns)")
    ax1.set_ylabel("Anode current (mA/cm)")
    ax1.set_title(r"(a) $p^+$--$n$ Diode Turn-Off")
    ax1.legend(fontsize=6.5, frameon=True)

    r_grid = np.linspace(0.5, 4.0, 100)
    ts_k_grid = mat.tau_p * (erfinv(1.0 / (1.0 + r_grid)) ** 2) * 1e9
    ax2.plot(r_grid, ts_k_grid, "k-", label="Kingston (1954) analytic")
    ax2.plot(
        [row["I_R_over_I_F"] for row in summary_rows],
        [row["t_50_ns"] for row in summary_rows],
        "o", markersize=5, label=r"SimTCAD ($t_{50}$)",
    )
    ax2.set_xlabel(r"Reverse-to-forward current ratio $I_R / I_F$")
    ax2.set_ylabel(r"Storage / recovery time (ns)")
    ax2.set_title(r"(b) Storage Time vs. Kingston ($\tau_p=50$ ns)")
    ax2.legend(fontsize=6.5, frameon=True)

    fig.tight_layout()
    fig_path = OUT_DIR / "fig1_diode_reverse_recovery.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    return {"cases": summary_rows, "figure": str(fig_path)}


def run_mosfet_gate_step() -> dict:
    """Validate planar n-MOSFET gate step: RC response, KCL, charge conservation, steady-state == DC."""
    mesh = build_mosfet_2d(
        L_gate_um=1.0, nx_sd=6, nx_ch=14, ny_si_surf=10, ny_si_bulk=6, ny_ox=3,
        workfunction_shift=-0.56,
    )
    s_dc = DeviceSolver2D(mesh, MaterialParams(), SolverConfig(mobility_model="caughey_thomas", enable_srh=True))
    s_dc.solve_equilibrium()
    for vg in np.linspace(0.0, 1.2, 7):
        dc_end = s_dc.solve_bias({"drain": 0.05, "gate": float(vg), "source": 0.0, "bulk": 0.0})

    s_tr = DeviceSolver2D(mesh, MaterialParams(), SolverConfig(mobility_model="caughey_thomas", enable_srh=True))
    wf_vg = RampWaveform(v_start=0.0, v_end=1.2, t_start=0.0, t_end=1.0e-9)
    cfg = TransientConfig(
        method="tr_bdf2", t_start=0.0, t_end=5.0e-8,
        dt_init=1.0e-11, dt_max=2.0e-9, rtol=5.0e-4,
    )
    res = TransientSolver2D(s_tr, config=cfg).run(
        {"drain": 0.05, "gate": wf_vg, "source": 0.0, "bulk": 0.0}, initialize_dc=True
    )

    t = res.t
    i_sum = sum(res.currents[c] for c in mesh.contacts)
    max_kcl = float(np.max(np.abs(i_sum)))
    cum_int_ig = np.zeros_like(t)
    for k in range(1, t.size):
        cum_int_ig[k] = cum_int_ig[k - 1] + 0.5 * (
            res.displacement_currents["gate"][k] + res.displacement_currents["gate"][k - 1]
        ) * (t[k] - t[k - 1])
    dq_g = res.contact_charges["gate"] - res.contact_charges["gate"][0]
    q_err_pct = float(abs(cum_int_ig[-1] - dq_g[-1]) / max(abs(dq_g[-1]), 1e-30) * 100.0)
    id_err_pct = float(
        abs(res.currents["drain"][-1] - dc_end.currents["drain"])
        / max(abs(dc_end.currents["drain"]), 1e-30)
        * 100.0
    )

    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

    ax1.plot(t * 1e9, res.currents["drain"] * 1e3, label=r"$I_d(t)$ total")
    ax1.plot(t * 1e9, res.displacement_currents["gate"] * 1e3, "--", label=r"$I_{\mathrm{disp},g}(t)$")
    ax1.axhline(dc_end.currents["drain"] * 1e3, color="k", ls=":", lw=0.9, label="DC steady state")
    ax1.set_xlim(0, 5.0)
    ax1.set_xlabel("Time (ns)")
    ax1.set_ylabel("Current (mA/cm)")
    ax1.set_title(r"(a) MOSFET Gate Ramp ($0 \to 1.2$ V)")
    ax1.legend(fontsize=6.5, frameon=True)

    ax2.plot(t * 1e9, dq_g * 1e12, label=r"$\Delta Q_g(t)$ (Gauss)")
    ax2.plot(t * 1e9, cum_int_ig * 1e12, "--", label=r"$\int_0^t I_{\mathrm{disp},g}\,dt'$")
    ax2.set_xlim(0, 5.0)
    ax2.set_xlabel("Time (ns)")
    ax2.set_ylabel("Gate charge (pC/cm)")
    ax2.set_title(f"(b) Charge Conservation (err={q_err_pct:.2f}%)")
    ax2.legend(fontsize=6.5, frameon=True)

    fig.tight_layout()
    fig_path = OUT_DIR / "fig2_mosfet_gate_step.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    return {
        "n_steps": int(t.size - 1),
        "n_rejected": int(res.n_rejected),
        "max_kcl_A": max_kcl,
        "int_Idisp_g_C": float(cum_int_ig[-1]),
        "dQ_g_C": float(dq_g[-1]),
        "charge_conservation_err_pct": q_err_pct,
        "Id_transient_end_A": float(res.currents["drain"][-1]),
        "Id_DC_A": float(dc_end.currents["drain"]),
        "steady_state_err_pct": id_err_pct,
        "figure": str(fig_path),
    }


def run_trap_emission_validation() -> dict:
    """Validate SRH trap emission transient against analytic tau = 1 / e_n."""
    mesh = build_pn_diode_2d(
        length_um=2.0, height_um=0.2, junction_um=1.0,
        Na=1.0e16, Nd=1.0e16, nx_half=20, ny=3,
    )
    mat = MaterialParams(tau_n=1.0e-7, tau_p=1.0e-7)
    trap = TrapSpec(
        name="E_trap", kind="acceptor", conc=1.0e13,
        energy_eV=0.35, ref="Ec", sigma_n=1.0e-15, sigma_p=1.0e-18,
    )
    _, _, en, _ = trap.rate_parameters(mat)
    tau_ref = 1.0 / en

    def _run_method(method: str):
        s = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="constant", enable_srh=True))
        s.solve_equilibrium()
        for v in [-0.25, -0.5, -1.0]:
            s.solve_bias({"anode": v, "cathode": 0.0})
        x_si = mesh.x[s.si_nodes % mesh.nx]
        dep_idx = int(np.argmin(np.abs(x_si - 1.0e-4)))
        cfg = TransientConfig(
            method=method, t_start=0.0, t_end=5.0 * tau_ref,
            dt_init=0.02 * tau_ref, dt_max=0.15 * tau_ref,
            rtol=1.0e-4, save_snapshots=True,
        )
        res = TransientSolver2D(s, traps=[trap], config=cfg).run(
            {"anode": -1.0, "cathode": 0.0},
            initialize_dc=False,
            initial_ft=[np.ones(s.n_si, dtype=np.float64)],
        )
        ft_j = np.array([snap.ft[0][dep_idx] for snap in res.snapshots])
        ft_ex = np.exp(-res.t / tau_ref)
        mask = (res.t > 0.2 * tau_ref) & (res.t < 3.0 * tau_ref)
        slope, _ = np.polyfit(res.t[mask], np.log(ft_j[mask]), 1)
        tau_num = -1.0 / slope
        return res.t, ft_j, ft_ex, float(tau_num), float(np.max(np.abs(ft_j - ft_ex)))

    t_tr, ft_tr, ex_tr, tau_tr, err_tr = _run_method("tr_bdf2")
    t_b1, ft_b1, ex_b1, tau_b1, err_b1 = _run_method("bdf1")

    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

    t_dense = np.linspace(0.0, 5.0 * tau_ref, 200)
    ax1.plot(t_dense / tau_ref, np.exp(-t_dense / tau_ref), "k-", label=r"Analytic $e^{-t/\tau}$")
    ax1.plot(t_tr / tau_ref, ft_tr, "o", markersize=3, label="TR-BDF2")
    ax1.plot(t_b1 / tau_ref, ft_b1, "s", markersize=2.5, alpha=0.7, label="BDF1")
    ax1.set_xlabel(r"Normalized time $t / \tau$ ($\tau = 1/e_n$)")
    ax1.set_ylabel(r"Trap occupancy $f_t(t)$")
    ax1.set_title(r"(a) SRH Electron Trap Emission ($E_c - 0.35$ eV)")
    ax1.legend(fontsize=6.5, frameon=True)

    ax2.semilogy(t_tr / tau_ref, np.maximum(np.abs(ft_tr - ex_tr), 1e-8), "-o", markersize=2.5, label="TR-BDF2")
    ax2.semilogy(t_b1 / tau_ref, np.maximum(np.abs(ft_b1 - ex_b1), 1e-8), "--s", markersize=2.0, label="BDF1")
    ax2.set_xlabel(r"Normalized time $t / \tau$")
    ax2.set_ylabel(r"$|f_t(t) - e^{-t/\tau}|$")
    ax2.set_title("(b) Pointwise Occupancy Error")
    ax2.legend(fontsize=6.5, frameon=True)

    fig.tight_layout()
    fig_path = OUT_DIR / "fig3_trap_emission_transient.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    return {
        "tau_analytic_s": float(tau_ref),
        "tau_trbdf2_s": tau_tr,
        "tau_trbdf2_rel_err_pct": float(abs(tau_tr - tau_ref) / tau_ref * 100.0),
        "max_ft_err_trbdf2": err_tr,
        "tau_bdf1_s": tau_b1,
        "tau_bdf1_rel_err_pct": float(abs(tau_b1 - tau_ref) / tau_ref * 100.0),
        "max_ft_err_bdf1": err_b1,
        "figure": str(fig_path),
    }


def run_ac_mosc_and_mosfet_ft() -> dict:
    """Validate 2D MOS-C LF/HF C-V vs analytic theory and extract MOSFET f_T."""
    mesh_c = build_mos_capacitor_2d(
        width_x_um=0.5, H_si_um=1.0, t_ox_nm=15.0, Na_sub=1.0e17,
        workfunction_shift=-0.56, nx=4, ny_ox=4, ny_si_surf=28, ny_si_bulk=14,
    )
    s_c = DeviceSolver2D(
        mesh_c, MaterialParams(tau_n=1.0e-7, tau_p=1.0e-7),
        SolverConfig(mobility_model="constant", enable_srh=True),
    )
    ac_c = ACSolver2D(s_c)
    vg = np.linspace(-2.0, 2.0, 25)
    cv_lf = ac_c.sweep_cv("gate", vg, freq_hz=1.0e-4, reset_equilibrium=True)
    cv_hf = ac_c.sweep_cv("gate", vg, freq_hz=1.0e6, reset_equilibrium=True)
    ref = analytic_mosc_cv(
        vg, Na=1.0e17, t_ox_cm=15.0e-7, area_cm2=0.5e-4,
        workfunction_shift=-0.56, mat=s_c.mat,
    )
    Cox = float(ref["Cox"][0])
    lf_err_pct = float(np.max(np.abs(cv_lf.C - ref["C_lf"]) / Cox) * 100.0)
    hf_err_pct = float(np.max(np.abs(cv_hf.C - ref["C_hf"]) / Cox) * 100.0)

    mesh_m = build_mosfet_2d(
        L_gate_um=1.0, nx_sd=6, nx_ch=14, ny_si_surf=10, ny_si_bulk=6, ny_ox=3,
        workfunction_shift=-0.56,
    )
    s_m = DeviceSolver2D(mesh_m, MaterialParams(), SolverConfig(mobility_model="caughey_thomas", enable_srh=True))
    s_m.solve_equilibrium()
    for vd in np.linspace(0.2, 1.0, 5):
        s_m.solve_bias({"drain": float(vd), "gate": 1.5, "source": 0.0, "bulk": 0.0})
    ac_m = ACSolver2D(s_m)
    ft = ac_m.extract_ft(
        {"drain": 1.0, "gate": 1.5, "source": 0.0, "bulk": 0.0},
        freqs_hz=np.logspace(6, 11, 26),
    )

    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

    ax1.plot(vg, ref["C_lf"] / Cox, "k-", lw=1.0, label="Analytic LF")
    ax1.plot(vg, ref["C_hf"] / Cox, "k--", lw=1.0, label="Analytic HF")
    ax1.plot(vg, cv_lf.C / Cox, "o", markersize=3, label=r"SimTCAD LF ($10^{-4}$ Hz)")
    ax1.plot(vg, cv_hf.C / Cox, "s", markersize=2.8, label="SimTCAD HF (1 MHz)")
    ax1.set_xlabel(r"Gate voltage $V_g$ (V)")
    ax1.set_ylabel(r"Normalized capacitance $C / C_{\mathrm{ox}}$")
    ax1.set_title("(a) 2D MOS Capacitor C--V")
    ax1.legend(fontsize=6.0, frameon=True)

    h21_db = 20.0 * np.log10(np.maximum(ft.h21_mag, 1e-12))
    ax2.semilogx(ft.freqs_hz, h21_db, "-o", markersize=2.5, label=r"$|h_{21}| = |Y_{dg}/Y_{gg}|$")
    ax2.axhline(0.0, color="k", ls=":", lw=0.8)
    ax2.axvline(ft.fT_hz, color="r", ls="--", lw=0.9, label=rf"$f_T = {ft.fT_hz/1e9:.2f}$ GHz")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel(r"$|h_{21}|$ (dB)")
    ax2.set_title(r"(b) $1\,\mu\mathrm{m}$ n-MOSFET Current Gain")
    ax2.legend(fontsize=6.5, frameon=True)

    fig.tight_layout()
    fig_path = OUT_DIR / "fig4_mosc_cv_and_mosfet_ft.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    return {
        "mosc_Cox_F": Cox,
        "mosc_lf_max_err_pct": lf_err_pct,
        "mosc_hf_max_err_pct": hf_err_pct,
        "mosfet_gm_S": ft.gm_dc,
        "mosfet_Cgg_F": ft.Cgg_lf,
        "mosfet_fT_GHz": ft.fT_hz / 1e9,
        "mosfet_fT_quasistatic_GHz": ft.fT_quasistatic_hz / 1e9,
        "figure": str(fig_path),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "diode_reverse_recovery": run_diode_reverse_recovery(),
        "mosfet_gate_step": run_mosfet_gate_step(),
        "trap_emission": run_trap_emission_validation(),
        "ac_mosc_and_mosfet_ft": run_ac_mosc_and_mosfet_ft(),
    }
    out_json = OUT_DIR / "validation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Validation complete.")


if __name__ == "__main__":
    main()
