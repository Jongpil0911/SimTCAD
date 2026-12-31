"""Publication-quality 300 DPI SciencePlots figures for SimTCAD DTCO."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

from simtcad.dtco.bsim4 import BSIM4FitResult
from simtcad.dtco.circuits import (
    AnalyticVMResult,
    InverterTransientResult,
    InverterVTCResult,
    RingOscillatorResult,
)
from simtcad.dtco.tcad_extract import MOSFETDataset


def _apply_style() -> None:
    plt.style.use(["science", "ieee", "no-latex"])
    plt.rcParams.update({
        "text.usetex": False,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def plot_bsim4_fit(
    dataset: MOSFETDataset,
    fit: BSIM4FitResult,
    out_path: str | Path,
) -> Path:
    """Plot 3-panel SimTCAD 2D vs fitted BSIM4 comparison (Id-Vg, Id-Vd, Gate C-V)."""
    _apply_style()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    is_p = dataset.polarity == "pmos"
    sgn = -1.0 if is_p else 1.0
    label_dev = "PMOS" if is_p else "NMOS"
    vg_lbl = r"$|V_{GS}|$ (V)" if is_p else r"$V_{GS}$ (V)"
    vd_lbl = r"$|V_{DS}|$ (V)" if is_p else r"$V_{DS}$ (V)"
    id_lbl = r"$|I_D|$ (A/cm)" if is_p else r"$I_D$ (A/cm)"

    has_cv = dataset.cv_curve is not None and fit.eval_result.cv_cgg_F_per_cm is not None
    ncols = 3 if has_cv else 2
    fig, axes = plt.subplots(1, ncols, figsize=(7.1 if has_cv else 5.0, 2.35), constrained_layout=True)

    # Panel (a): Id-Vg log scale
    ax = axes[0]
    vg_l = sgn * np.asarray(dataset.id_vg_low_vd["vg"])
    id_l_t = np.abs(np.asarray(dataset.id_vg_low_vd["id_A_per_cm"]))
    id_l_m = np.abs(fit.eval_result.id_vg_low_A_per_cm)

    vg_h = sgn * np.asarray(dataset.id_vg_high_vd["vg"])
    id_h_t = np.abs(np.asarray(dataset.id_vg_high_vd["id_A_per_cm"]))
    id_h_m = np.abs(fit.eval_result.id_vg_high_A_per_cm)

    vd_l_abs = abs(float(dataset.id_vg_low_vd["vd"]))
    vd_h_abs = abs(float(dataset.id_vg_high_vd["vd"]))

    ax.semilogy(vg_l, np.maximum(id_l_t, 1e-14), "o", ms=3.0, mfc="none", color="C0", label=f"SimTCAD (|Vd|={vd_l_abs:g} V)")
    ax.semilogy(vg_l, np.maximum(id_l_m, 1e-14), "-", lw=1.1, color="C0", label=f"BSIM4 (|Vd|={vd_l_abs:g} V)")
    ax.semilogy(vg_h, np.maximum(id_h_t, 1e-14), "s", ms=3.0, mfc="none", color="C1", label=f"SimTCAD (|Vd|={vd_h_abs:g} V)")
    ax.semilogy(vg_h, np.maximum(id_h_m, 1e-14), "--", lw=1.1, color="C1", label=f"BSIM4 (|Vd|={vd_h_abs:g} V)")
    ax.set_xlabel(vg_lbl)
    ax.set_ylabel(id_lbl)
    ax.set_ylim(1e-13, max(float(np.max(id_h_t)) * 3.0, 1.0))
    ax.set_title(f"(a) {label_dev} $I_D$-$V_G$ (RMS {fit.rms_log10_id:.3f} dec)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.85, fontsize=5.5)

    # Panel (b): Id-Vd linear scale
    ax = axes[1]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    for idx, (blk, m_arr) in enumerate(zip(dataset.id_vd_curves, fit.eval_result.id_vd_A_per_cm)):
        c = colors[idx % len(colors)]
        vds = sgn * np.asarray(blk["vd"])
        it = np.abs(np.asarray(blk["id_A_per_cm"]))
        im = np.abs(m_arr)
        vg_abs = abs(float(blk["vg"]))
        ax.plot(vds, it, "o", ms=2.5, mfc="none", color=c, markevery=2)
        ax.plot(vds, im, "-", lw=1.0, color=c, label=f"|Vg|={vg_abs:g} V")
    ax.set_xlabel(vd_lbl)
    ax.set_ylabel(id_lbl)
    ymax_vd = max(float(np.max(np.abs(b["id_A_per_cm"]))) for b in dataset.id_vd_curves)
    ax.set_ylim(-0.02 * ymax_vd, 1.28 * ymax_vd)
    ax.set_title(f"(b) {label_dev} $I_D$-$V_D$ (RMS {fit.rms_rel_idvd_pct:.2f}%)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.85, fontsize=5.5, ncol=2)

    # Panel (c): Gate C-V
    if has_cv:
        ax = axes[2]
        vgs_cv = np.asarray(dataset.cv_curve["vg"])
        ct = np.asarray(dataset.cv_curve["cgg_F_per_cm"]) * 1e12  # pF/cm
        cm = fit.eval_result.cv_cgg_F_per_cm * 1e12
        ax.plot(vgs_cv, ct, "o", ms=3.0, mfc="none", color="C0", label="SimTCAD AC (1 MHz)")
        ax.plot(vgs_cv, cm, "-", lw=1.1, color="C1", label="BSIM4 (CAPMOD=2)")
        ax.set_xlabel(r"$V_G$ (V)")
        ax.set_ylabel(r"$C_{gg}$ (pF/cm)")
        ax.set_title(f"(c) {label_dev} Gate C-V (RMS {fit.cv_rms_rel_pct:.1f}%)")
        ax.legend(loc="lower right" if not is_p else "lower left", frameon=True, framealpha=0.85, fontsize=5.5)

    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_cmos_circuits(
    vtc: InverterVTCResult,
    avm: AnalyticVMResult,
    tran: InverterTransientResult,
    ro: RingOscillatorResult,
    out_path: str | Path,
) -> Path:
    """Plot 3-panel CMOS circuit verification: Inverter VTC, Inverter Transient, Ring Oscillator."""
    _apply_style()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), constrained_layout=True)

    # Panel (a): Inverter VTC
    ax = axes[0]
    ax.plot(vtc.vin, vtc.vout, "-", lw=1.3, color="C0", label="ngspice BSIM4")
    ax.plot([0, vtc.vdd], [0, vtc.vdd], ":", lw=0.8, color="0.5", label=r"$V_{out}=V_{in}$")
    ax.plot([vtc.vm], [vtc.vm], "o", ms=4.5, color="C1", label=f"Sim $V_M$={vtc.vm:.3f} V")
    ax.axvline(avm.vm_square_law_V, ls="--", lw=0.9, color="C2", label=f"Sq-law {avm.vm_square_law_V:.3f} V")
    ax.axvline(avm.vm_vel_sat_V, ls="-.", lw=0.9, color="C3", label=f"Vel-sat {avm.vm_vel_sat_V:.3f} V")
    ax.set_xlabel(r"$V_{in}$ (V)")
    ax.set_ylabel(r"$V_{out}$ (V)")
    ax.set_xlim(0, vtc.vdd)
    ax.set_ylim(-0.05, vtc.vdd + 0.05)
    ax.set_title(f"(a) Inverter VTC (Gain={vtc.peak_gain:.1f})")
    ax.legend(loc="lower left", frameon=True, framealpha=0.85, fontsize=5.3)

    # Panel (b): Inverter transient (stage 3)
    ax = axes[1]
    t_ns = tran.time_s * 1e9
    ax.plot(t_ns, tran.vin_stage, "--", lw=1.0, color="C0", label=r"$V_{in}$ (stage 3)")
    ax.plot(t_ns, tran.vout_stage, "-", lw=1.2, color="C1", label=r"$V_{out}$ (stage 3)")
    ax.axhline(0.5 * tran.vdd, ls=":", lw=0.7, color="0.5")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Voltage (V)")
    ax.set_ylim(-0.15, tran.vdd * 1.28)
    ax.set_title(f"(b) Transient ($t_{{pd}}$={tran.t_pd_s*1e12:.1f} ps)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.85, fontsize=5.5)

    # Panel (c): Ring oscillator steady-state waveform (zoom to ~3.5 cycles)
    ax = axes[2]
    t_ro_ns = ro.time_s * 1e9
    t_end = t_ro_ns[-1]
    t_win = min(3.5 * ro.period_s * 1e9, t_end)
    mask = t_ro_ns >= (t_end - t_win)
    ax.plot(t_ro_ns[mask] - t_ro_ns[mask][0], ro.v_node0[mask], "-", lw=1.1, color="C0",
            label=f"Sim $f$={ro.freq_hz*1e-6:.2f} MHz")
    if ro.freq_analytic_hz is not None:
        ax.plot([], [], " ", label=f"$1/(2Nt_{{pd}})$={ro.freq_analytic_hz*1e-6:.2f} MHz")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel(r"$V(n_0)$ (V)")
    err_str = f", err {ro.freq_err_pct:.2f}%" if ro.freq_err_pct is not None else ""
    ax.set_ylim(-0.15, ro.vdd * 1.28)
    ax.set_title(f"(c) {ro.stages}-Stage RO{err_str}")
    ax.legend(loc="upper right", frameon=True, framealpha=0.85, fontsize=5.5)

    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out
