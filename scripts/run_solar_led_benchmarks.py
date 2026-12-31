"""Solar cell / LED benchmarks: optics, TMM ARC, illuminated IV, EQE, ABC droop, LED sweep.

Reference values are tagged measured / simulated-literature / analytic.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

from simtcad.device import led, optics
from simtcad.device.solar import (
    SolarCellSimulator, SolarCellStack, ideal_diode_voc, sq_detailed_balance_jsc,
)

plt.style.use(["science", "ieee", "no-latex"])
OUT = Path(__file__).resolve().parents[1] / "results" / "solar_led"
OUT.mkdir(parents=True, exist_ok=True)
UNVAL = OUT.parent / "solar_led_unvalidated"
WRITE_UNVALIDATED = any(f in sys.argv for f in ("--unvalidated", "--unvalidated-led"))
unvalidated = {"status": "unvalidated example; no literature comparison"}
if WRITE_UNVALIDATED:
    UNVAL.mkdir(parents=True, exist_ok=True)
ARC = [(2.0, 75.0)]  # 75 nm SiN-like ARC, n = 2.0

summary = {"reference_sources": {"optical": optics.OPTICAL_SOURCES, "spectrum": optics.SPECTRUM_SOURCE}}

# ---- Fig 1: input optical data (measured n, k) and AM1.5G spectrum
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for mat, lab in (("Si", "Si, measured (Green 2008)"), ("GaAs", "GaAs, measured (Aspnes 1986)")):
    w_m, n_m, k_m = optics.load_nk(mat)
    ax[0].plot(w_m, n_m, label=lab)
    ax[1].semilogy(w_m, np.where(k_m > 0, k_m, np.nan), label=lab)
ax[0].set_xlabel("Wavelength (nm)"); ax[0].set_ylabel("n"); ax[0].legend(fontsize=5)
ax[1].set_xlabel("Wavelength (nm)"); ax[1].set_ylabel("k"); ax[1].legend(fontsize=5)
ws, irr = optics.load_am15g()
m = ws <= 2500
ax[2].plot(ws[m], irr[m], label="ASTM G173-03 (SMARTS)")
ax[2].set_xlabel("Wavelength (nm)"); ax[2].set_ylabel("AM1.5G (W m$^{-2}$ nm$^{-1}$)"); ax[2].legend(fontsize=5)
fig.tight_layout(); fig.savefig(OUT / "fig1_optics_input.png", dpi=300); plt.close(fig)

stack = SolarCellStack(layers=[(0.5, 1e19), (199.5, -1e16)])
sim = SolarCellSimulator(stack)
x = sim.mesh.x
summary["optics"] = {
    "am15g_integrated_W_m2": optics.spectrum_power_density(),
    "sq_max_jsc_si_1p12eV_mA_cm2": sq_detailed_balance_jsc(1.12) * 1e3,
    "sq_tag": "analytic (Shockley-Queisser: all AM1.5G photons above Eg collected, ASTM G173)",
}
if WRITE_UNVALIDATED:
    p_bare = optics.beer_lambert_generation(x, "Si", thickness_cm=stack.thickness_cm, bandgap_eV=1.12)
    p_arc = optics.beer_lambert_generation(x, "Si", thickness_cm=stack.thickness_cm, bandgap_eV=1.12, arc_layers=ARC)
    p_rr = optics.beer_lambert_generation(x, "Si", thickness_cm=stack.thickness_cm, bandgap_eV=1.12, arc_layers=ARC, rear_reflectance=0.9)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for p, lab in ((p_bare, "bare Si"), (p_arc, "75 nm ARC n=2"), (p_rr, "ARC + rear reflector 0.9")):
        ax.loglog(p.x_cm * 1e4, p.generation, label=lab)
    ax.set_xlabel("Depth (um)"); ax.set_ylabel("G (cm$^{-3}$ s$^{-1}$)"); ax.legend(fontsize=5)
    fig.tight_layout(); fig.savefig(UNVAL / "generation_unvalidated.png", dpi=300); plt.close(fig)
    unvalidated["absorbed_photon_current_mA_cm2"] = {
        "bare": optics.photocurrent_density_max(p_bare) * 1e3,
        "arc": optics.photocurrent_density_max(p_arc) * 1e3,
        "arc_rear_reflector": optics.photocurrent_density_max(p_rr) * 1e3,
    }

# ---- Fig 2: TMM vs analytic quarter-wave ARC
fig, ax = plt.subplots(figsize=(3.4, 2.6))
tmm_rows = []
for ns in (3.5, 4.0):
    n1 = np.sqrt(ns)
    lams = np.linspace(400, 1100, 141)
    Rt = np.array([optics.tmm_normal(l, [(n1, 600.0 / (4 * n1))], 1.0, ns)[0] for l in lams])
    ax.plot(lams, Rt * 100, label=f"TMM ns={ns}")
    Ra = optics.quarter_wave_arc_reflectance(n1, ns)
    R600 = optics.tmm_normal(600.0, [(n1, 600.0 / (4 * n1))], 1.0, ns)[0]
    ax.plot([600], [Ra * 100], "o", ms=4, mfc="none", label=f"analytic QW ns={ns}")
    tmm_rows.append({"n_substrate": ns, "n_arc": float(n1), "R_tmm_at_600nm": R600, "R_analytic": Ra,
                     "abs_diff": abs(R600 - Ra), "R_bare": optics.bare_reflectance(ns), "tag": "analytic"})
ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Reflectance (%)"); ax.legend(fontsize=5)
fig.tight_layout(); fig.savefig(OUT / "fig2_tmm_arc.png", dpi=300); plt.close(fig)
summary["tmm_vs_analytic_quarter_wave"] = tmm_rows

# ---- Fig 3: Voc vs ideal-diode analytic Voc
iv = {}
curves = {}
Vs = np.unique(np.concatenate([np.arange(0, 0.5, 0.05), np.arange(0.5, 0.66, 0.01)]))
for label, kw in (("ARC", dict(arc_layers=ARC)), ("ARC + rear reflector", dict(arc_layers=ARC, rear_reflectance=0.9))):
    s = SolarCellSimulator(stack)
    s.illuminate_am15g(bandgap_eV=1.12, **kw)
    r = s.sweep(Vs)
    j0 = s.dark_saturation_current()
    v_ideal = ideal_diode_voc(r.jsc, j0, vt=stack.material.V_T)
    iv[label] = {"voc_V": r.voc, "voc_ideal_diode_V": v_ideal,
                 "voc_difference_mV": 1e3 * (r.voc - v_ideal),
                 "voc_tag": "analytic ideal-diode Voc = VT ln(Jsc/J0 + 1)",
                 "converged": r.converged}
    curves[label] = (r, j0)
fig, ax = plt.subplots(figsize=(3.4, 2.6))
idx = np.arange(len(iv))
ax.bar(idx - 0.18, [v["voc_V"] for v in iv.values()], 0.36, label="Simulation")
ax.bar(idx + 0.18, [v["voc_ideal_diode_V"] for v in iv.values()], 0.36, label="Ideal diode (analytic)")
ax.set_xticks(idx); ax.set_xticklabels(list(iv))
ax.set_ylabel("Voc (V)"); ax.set_ylim(0, 0.7); ax.legend(fontsize=6)
fig.tight_layout(); fig.savefig(OUT / "fig3_voc.png", dpi=300); plt.close(fig)
summary["solar_iv"] = iv
summary["solar_iv"]["model_note"] = "n+p Si, 0.5 um 1e19 emitter / 199.5 um 1e16 base, SRH tau 1e-7 s, Auger on, 75 nm n=2 ARC"

# ---- Unvalidated: full IV, Jsc/FF/efficiency, EQE / IQE
if WRITE_UNVALIDATED:
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    unvalidated["solar_iv"] = {}
    for label, (r, j0) in curves.items():
        ax.plot(r.voltage, r.current_density * 1e3, label=label)
        unvalidated["solar_iv"][label] = {"jsc_mA_cm2": r.jsc * 1e3, "ff": r.ff, "efficiency": r.efficiency,
                                          "j0_dark_A_cm2": j0}
        np.savetxt(UNVAL / f"iv_{label.replace(' ', '_').replace('+', 'plus')}.csv", np.c_[r.voltage, r.current_density],
                   delimiter=",", header="V,J_A_cm2", comments="")
    ax.set_xlim(0, 0.65); ax.set_ylim(0, 40)
    ax.set_xlabel("Voltage (V)"); ax.set_ylabel("J (mA/cm$^2$)"); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(UNVAL / "fig3_solar_iv.png", dpi=300); plt.close(fig)

    s = SolarCellSimulator(stack)
    wls = np.arange(350, 1151, 25)
    e = s.eqe(wls, arc_layers=ARC, bandgap_eV=1.12)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot(e["wavelength_nm"], e["eqe"] * 100, label="EQE")
    ax.plot(e["wavelength_nm"], e["iqe"] * 100, "--", label="IQE")
    ax.plot(e["wavelength_nm"], e["reflectance"] * 100, ":", label="R")
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("(%)"); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(UNVAL / "fig4_eqe.png", dpi=300); plt.close(fig)
    np.savetxt(UNVAL / "eqe.csv", np.c_[e["wavelength_nm"], e["eqe"], e["iqe"], e["reflectance"]], delimiter=",",
               header="wavelength_nm,eqe,iqe,reflectance", comments="")
    unvalidated["eqe"] = {str(int(w)): {"eqe": float(q), "iqe": float(i)} for w, q, i in zip(e["wavelength_nm"], e["eqe"], e["iqe"]) if int(w) % 100 == 0}

# ---- Fig 5: ABC IQE
A, B, C = 1.0e7, 1.0e-10, 3.0e-29
d = 3e-7
n = np.geomspace(1e15, 1e20, 300)
J = led.abc_current_density(n, A, B, C, d)
iqe = led.abc_iqe(n, A, B, C)
n_peak, iqe_max = led.abc_peak_analytic(A, B, C)
k = int(np.argmax(iqe))
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.semilogx(J, iqe * 100, label="ABC model (illustrative)")
ax.semilogx(J, led.abc_iqe_vs_current(J, A, B, C, d) * 100, "--", label="cubic solve check")
ax.axhline(iqe_max * 100, color="gray", lw=0.6)
ax.set_xlabel("J (A/cm$^2$)"); ax.set_ylabel("IQE (%)"); ax.legend(fontsize=6)
fig.tight_layout(); fig.savefig(OUT / "fig5_abc_iqe_droop.png", dpi=300); plt.close(fig)
summary["abc_model"] = {
    "A_s-1": A, "B_cm3_s-1": B, "C_cm6_s-1": C, "active_thickness_cm": d,
    "parameters_tag": "illustrative GaN-LED-like values, not fitted to a specific paper",
    "n_peak_analytic_cm-3": n_peak, "iqe_max_analytic": iqe_max,
    "n_peak_numerical_cm-3": float(n[k]), "iqe_max_numerical": float(iqe[k]),
    "J_at_peak_A_cm2": float(J[k]),
    "tag": "analytic",
}

# The drift-diffusion LED forward sweep has no literature reference yet.
# Code is kept as an unvalidated example; opt in with --unvalidated-led, which
# writes outside the published results directory.
if WRITE_UNVALIDATED:
    led_stack = SolarCellStack(layers=[(0.3, -1e18), (0.2, 1e16), (2.0, 1e17)])
    Vl = np.arange(0.40, 0.86, 0.025)
    pts = led.led_forward_sweep(led_stack, Vl, B_rad=led.B_RADIATIVE["Si"], photon_energy_eV=1.12)
    np.savetxt(UNVAL / "led_dd_sweep_unvalidated.csv",
               np.array([[p.voltage, p.current_density, p.iqe, p.emitted_power_density] for p in pts]),
               delimiter=",", header="V,J_A_cm2,iqe,emitted_W_cm2", comments="")
for _old in ("fig1_optics_generation.png", "fig3_solar_iv.png", "fig4_eqe.png", "fig6_led_dd_sweep.png",
             "eqe.csv", "iv_ARC.csv", "iv_ARC_plus_rear_reflector.csv"):
    (OUT / _old).unlink(missing_ok=True)
if WRITE_UNVALIDATED:
    with open(UNVAL / "summary_unvalidated.json", "w") as f:
        json.dump(unvalidated, f, indent=2)

summary["optics"]["am15g_reference"] = {"value_W_m2": 1000.0, "tag": "standard",
                                        "source": "ASTM G173-03 AM1.5G nominal integrated irradiance"}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps({k: summary[k] for k in ("optics", "tmm_vs_analytic_quarter_wave", "solar_iv", "abc_model")}, indent=1))
