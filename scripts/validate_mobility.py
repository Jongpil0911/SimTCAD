"""Validation of the mobility / BGN / SRH-lifetime models against published values.

Clean-room: reference numbers are taken from the original papers (as read on page images and
recorded in the local provenance register of tcad-refs/drift-diffusion-tcad, or from
open-access measured data), never from commercial manuals.

Writes results/mobility_validation/{*.png, summary.json, comparison.csv}.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

from simtcad.device.mobility_models import (
    MASETTI_PARAMS, bandgap_narrowing, lombardi_surface_mobility, masetti_mobility,
    philips_mobility, srh_lifetime_doping,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d

plt.style.use(["science", "ieee", "no-latex"])
OUT = Path(__file__).resolve().parents[1] / "results" / "mobility_validation"
OUT.mkdir(parents=True, exist_ok=True)
VT300 = 1.380649e-23 * 300.0 / 1.602176634e-19
rows: list[dict] = []
summary: dict = {}


def rec(model, quantity, ref_src, ref, val, note=""):
    err = 100.0 * (val - ref) / ref if ref else float("nan")
    rows.append(dict(model=model, quantity=quantity, reference_source=ref_src,
                     reference=ref, simtcad=val, error_pct=err, note=note))


# ---------------------------------------------------------------- Masetti 1983
# Independent transcription of Masetti et al., IEEE TED 30 (1983) 764, eqs. (1) and (4), Table I.
REF_MAS = {
    "electron_As": dict(mu_min1=52.2, mu_max=1417.0, mu_min2=43.4, Cr=9.68e16, Cs=3.43e20, alpha=0.680, beta=2.00),
    "electron_P": dict(mu_min1=68.5, mu_max=1414.0, mu_min2=56.1, Cr=9.20e16, Cs=3.41e20, alpha=0.711, beta=1.98),
    "hole_B": dict(mu_min1=44.9, mu_max=470.5, mu_min2=29.0, Cr=2.23e17, Cs=6.10e20, alpha=0.719, Pc=9.23e16, beta=2.00),
}


def mas_ref(N, key):
    q = REF_MAS[key]
    tail = q["mu_min2"] / (1.0 + (q["Cs"] / N) ** q["beta"])
    if key == "hole_B":
        return q["mu_min1"] * np.exp(-q["Pc"] / N) + q["mu_max"] / (1.0 + (N / q["Cr"]) ** q["alpha"]) - tail
    return q["mu_min1"] + (q["mu_max"] - q["mu_min1"]) / (1.0 + (N / q["Cr"]) ** q["alpha"]) - tail


N = np.logspace(13, 21, 161)
z = np.zeros_like(N)
fig, ax = plt.subplots(figsize=(3.5, 2.7))
mas_err = {}
for key, dop, idx, lab in [("electron_As", "As", 0, r"electrons (As)"),
                          ("electron_P", "P", 0, r"electrons (P)"),
                          ("hole_B", "As", 1, r"holes (B)")]:
    ours = masetti_mobility(N if idx == 0 else z, z if idx == 0 else N, n_dopant=dop)[idx]
    ref = mas_ref(N, key)
    e = float(np.max(np.abs(ours / ref - 1.0)) * 100)
    mas_err[key] = e
    line, = ax.loglog(N, ours, label=lab + " SimTCAD")
    ax.loglog(N[::10], ref[::10], "o", ms=2.5, mfc="none", color=line.get_color(), label=lab + " eq.")
    for Nd in (1e15, 1e17, 1e19, 1e20):
        o = float(np.ravel(masetti_mobility(np.array([Nd if idx == 0 else 0.0]), np.array([0.0 if idx == 0 else Nd]), n_dopant=dop)[idx])[0])
        rec("Masetti 1983", f"{lab} mu(N={Nd:.0e})", "Masetti 1983 eq.(1)/(4), Table I",
            float(np.ravel(mas_ref(np.array([Nd]), key))[0]), o, f"max curve error {e:.2e} %")
ax.set_xlabel(r"Total doping $N$ (cm$^{-3}$)")
ax.set_ylabel(r"Bulk mobility (cm$^2$/Vs)")
ax.legend(fontsize=5)
fig.tight_layout()
fig.savefig(OUT / "masetti_mobility.png", dpi=300)
plt.close(fig)
summary["masetti_max_curve_error_pct"] = mas_err
summary["masetti_params_match_table_I"] = all(
    all(abs(MASETTI_PARAMS[k][p] - v) <= 1e-12 * max(1.0, abs(v)) for p, v in REF_MAS[k].items()) for k in REF_MAS)

# ---------------------------------------------------------------- Klaassen 1992 (Philips)
# Majority curves: Klaassen 1992 reduces to the Masetti majority fit at 300 K.
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
maj_n = philips_mobility(N, z, N, z)[0]
maj_p = philips_mobility(z, N, z, N)[1]
min_n = philips_mobility(z, N, np.full_like(N, 1e3), N)[0]   # electrons in p-type
min_p = philips_mobility(N, z, N, np.full_like(N, 1e3))[1]   # holes in n-type
mas_n = masetti_mobility(N, z, "As")[0]
mas_p = masetti_mobility(z, N)[1]
sel = (N >= 1e14) & (N <= 1e20)
summary["klaassen_majority_vs_masetti_max_pct"] = {
    "electron": float(np.max(np.abs(maj_n[sel] / mas_n[sel] - 1)) * 100),
    "hole": float(np.max(np.abs(maj_p[sel] / mas_p[sel] - 1)) * 100),
}
for Nd in (1e16, 1e17, 1e18, 1e19, 1e20):
    i = int(np.argmin(np.abs(N - Nd)))
    rec("Klaassen 1992", f"majority electron mu(N={Nd:.0e})", "Masetti majority fit (Klaassen reduces to it)", float(mas_n[i]), float(maj_n[i]))
    rec("Klaassen 1992", f"majority hole mu(N={Nd:.0e})", "Masetti majority fit (Klaassen reduces to it)", float(mas_p[i]), float(maj_p[i]))
axs[0].loglog(N, maj_n, label="majority e, Klaassen")
axs[0].loglog(N, min_n, "--", label="minority e in p-Si, Klaassen")
axs[0].loglog(N, maj_p, label="majority h, Klaassen")
axs[0].loglog(N, min_p, "--", label="minority h in n-Si, Klaassen")
axs[0].loglog(N, mas_n, ":", color="k", lw=0.6, label="Masetti e/h")
axs[0].loglog(N, mas_p, ":", color="k", lw=0.6)
# Sproul & Green 1991, J. Appl. Phys. 70, 846, Table I: minority-electron diffusivity in p-type Si, 300 K
sproul = [(1.42e14, 36.6, 1.8), (13.5e14, 34.6, 2.0), (68.8e14, 31.1, 3.0), (362e14, 24.5, 5.5)]
sp_N = np.array([s[0] for s in sproul])
sp_mu = np.array([s[1] for s in sproul]) / VT300
sp_u = np.array([s[2] for s in sproul]) / VT300
kl = philips_mobility(np.zeros_like(sp_N), sp_N, np.full_like(sp_N, 1e3), sp_N)[0]
axs[0].errorbar(sp_N, sp_mu, yerr=sp_u, fmt="s", ms=3, color="r", label="minority e, Sproul \& Green 1991")
for (nn, _, _), m, k in zip(sproul, sp_mu, kl):
    rec("Klaassen 1992", f"minority electron mu in p-Si, NA={nn:.2e}", "Sproul & Green 1991 Table I (Dn/VT)", float(m), float(k))
axs[0].set_xlim(1e14, 1e20)
axs[0].set_xlabel(r"Doping (cm$^{-3}$)")
axs[0].set_ylabel(r"Mobility (cm$^2$/Vs)")
axs[0].legend(fontsize=4.5)

# ---------------------------------------------------------------- Slotboom / Klaassen BGN
Nb = np.logspace(16, 20.5, 200)


def slot_ref(Nx, V1, Nref, off=0.0):
    x = np.log(Nx / Nref)
    return np.maximum(off + V1 * (x + np.sqrt(x * x + 0.5)), 0.0)


bgn_err = {}
for name, V1, Nref, off, ls in [("slotboom", 9.0e-3, 1.0e17, 0.0, "-"),
                               ("klaassen", 6.92e-3, 1.3e17, 0.0, "--")]:
    ours = bandgap_narrowing(Nb, name)
    ref = slot_ref(Nb, V1, Nref, off)
    axs[1].semilogx(Nb, ours * 1e3, ls, label=f"{name} SimTCAD")
    axs[1].semilogx(Nb[::12], ref[::12] * 1e3, "o", ms=2.5, mfc="none", label=f"{name} published form")
    for Nd in (1e17, 1e18, 1e19, 1e20):
        o = float(bandgap_narrowing(np.array([Nd]), name)[0])
        r = float(slot_ref(np.array([Nd]), V1, Nref, off)[0])
        if name == "klaassen":
            # our implementation carries an offset of -4.795 meV (see docs)
            rec("Klaassen-Slotboom-de Graaff 1992 BGN", f"dEg(N={Nd:.0e}) [meV]",
                "Klaassen et al. 1992 form V1=6.92 meV, Nref=1.3e17 (no offset)", r * 1e3, o * 1e3,
                "implementation includes offset -4.795 meV")
        else:
            rec("Slotboom-de Graaff 1976 BGN", f"dEg(N={Nd:.0e}) [meV]",
                "Slotboom & de Graaff 1976 eq.(18): 9 meV, 1e17", r * 1e3, o * 1e3)
    m = ref > 5e-3
    bgn_err[name] = float(np.max(np.abs(ours[m] - ref[m])) * 1e3)
axs[1].set_xlabel(r"Total doping $N$ (cm$^{-3}$)")
axs[1].set_ylabel(r"Apparent bandgap narrowing (meV)")
axs[1].legend(fontsize=5)
fig.tight_layout()
fig.savefig(OUT / "klaassen_mobility_and_bgn.png", dpi=300)
plt.close(fig)
summary["bgn_max_abs_error_meV_where_ref_gt_5meV"] = bgn_err

# device-level BGN: diode forward current at 0.4 V, Na=Nd=1e18
mesh = build_pn_diode_2d(length_um=2.0, height_um=0.5, junction_um=1.0, Na=1e18, Nd=1e18, nx_half=35, ny=5)
bgn_dev = {}
for b in ("none", "slotboom", "klaassen"):
    s = DeviceSolver2D(mesh, config=SolverConfig(mobility_model="constant", bgn_model=b))
    r = s.sweep_bias("anode", [0.4], reset_equilibrium=True)
    bgn_dev[b] = float(r[0].currents["anode"])
summary["diode_1e18_I_0p4V_A_per_cm"] = bgn_dev
for b in ("slotboom", "klaassen"):
    dEg = float(bandgap_narrowing(np.array([1e18]), b)[0])
    summary.setdefault("diode_bgn_ratio", {})[b] = dict(
        simulated=bgn_dev[b] / bgn_dev["none"], nie2_ratio_at_1e18=float(np.exp(dEg / VT300)))

# SRH doping dependence
s = DeviceSolver2D(mesh, config=SolverConfig(srh_lifetime_model="doping"))
summary["srh_tau_n_range_s_diode_1e18"] = [float(s.node_tau_n.min()), float(s.node_tau_n.max())]
tn, _ = srh_lifetime_doping(np.array([1e14, 1e16, 1e18]))
summary["srh_tau_n_vs_N"] = {f"{n:.0e}": float(t) for n, t in zip([1e14, 1e16, 1e18], tn)}

# ---------------------------------------------------------------- Lombardi 1988 trends
mos = build_mosfet_2d(L_gate_um=1.0, L_sd_um=0.5, H_si_um=0.8, t_ox_nm=15.0, xj_um=0.15, Na_sub=1e17,
                      Nd_sd=1e19, workfunction_shift=-0.56, nx_sd=10, nx_ch=24, ny_si_surf=14, ny_si_bulk=8, ny_ox=4)
vgs = np.linspace(0.0, 2.5, 26)
idvg = {}
for mm in ("caughey_thomas", "lombardi", "lombardi_caughey_thomas_canali"):
    s = DeviceSolver2D(mos, config=SolverConfig(mobility_model=mm))
    res = s.sweep_bias("gate", vgs, fixed_biases={"drain": 0.05}, reset_equilibrium=True)
    idvg[mm] = dict(id=[abs(float(r.currents["drain"])) for r in res], conv=all(r.converged for r in res))
    if mm == "lombardi":
        s_edge_N = np.asarray(s._edge_N).copy()
        eperp = np.asarray(s.last_E_perp).copy()
        mu_edge = np.asarray(s.last_mu_n_edge).copy()
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
for mm, d in idvg.items():
    axs[0].plot(vgs, np.array(d["id"]) * 1e3, label=mm)
axs[0].set_xlabel(r"$V_{GS}$ (V)")
axs[0].set_ylabel(r"$I_D$ (mA/cm) at $V_{DS}=0.05$ V")
axs[0].legend(fontsize=5)
E = np.logspace(3, 6.5, 120)
lomb = {}
for Nch in (1e16, 1e17, 1e18):
    mu_b = float(np.ravel(masetti_mobility(np.array([0.0]), np.array([Nch]))[0])[0])
    mu, _ = lombardi_surface_mobility(np.full_like(E, mu_b), np.full_like(E, mu_b), E, np.full_like(E, Nch))
    axs[1].loglog(E, mu, label=rf"$N_A=10^{{{int(np.log10(Nch))}}}$ cm$^{{-3}}$")
    lomb[f"{Nch:.0e}"] = {f"E={e:.0e}": float(np.interp(np.log(e), np.log(E), mu)) for e in (1e4, 1e5, 3e5, 1e6)}
# high-field slope (surface roughness ~ E^-2 in Lombardi 1988 for electrons, gamma=2)
mu_hi, _ = lombardi_surface_mobility(np.full_like(E, 1417.0), np.full_like(E, 1417.0), E, np.full_like(E, 1e17))
slope = float(np.polyfit(np.log(E[E > 1.5e6]), np.log(mu_hi[E > 1.5e6]), 1)[0])
summary["lombardi_high_field_log_slope"] = slope
summary["lombardi_mu_vs_Eperp"] = lomb
axs[1].set_xlabel(r"Normal field $E_\perp$ (V/cm)")
axs[1].set_ylabel(r"Electron surface mobility (cm$^2$/Vs)")
axs[1].legend(fontsize=5)
fig.tight_layout()
fig.savefig(OUT / "lombardi_surface_mobility.png", dpi=300)
plt.close(fig)

# device-level: edge mobility vs normal field at Vg=2.5 V (channel edges near the interface)
# keep channel edges only (bulk doping ~1e17); S/D edges at 1e19-1e20 have low bulk mobility
ok = (eperp > 1e3) & (mu_edge > 0) & (np.asarray(s_edge_N) < 1e18)
fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.loglog(eperp[ok], mu_edge[ok], ".", ms=2, label=r"MOSFET edges, $V_{GS}=2.5$ V")
ax.set_xlabel(r"Normal field $E_\perp$ (V/cm)")
ax.set_ylabel(r"Edge electron mobility (cm$^2$/Vs)")
ax.legend(fontsize=5)
fig.tight_layout()
fig.savefig(OUT / "lombardi_device_edges.png", dpi=300)
plt.close(fig)
i_ct = idvg["caughey_thomas"]["id"][-1]
summary["mosfet_Id_Vg2p5"] = {k: v["id"][-1] for k, v in idvg.items()}
summary["mosfet_Id_reduction_lombardi_pct"] = 100 * (1 - idvg["lombardi"]["id"][-1] / i_ct)
summary["mosfet_converged"] = {k: v["conv"] for k, v in idvg.items()}
# monotonic Id reduction with gate bias ratio
ratio = np.array(idvg["lombardi"]["id"]) / np.maximum(np.array(idvg["caughey_thomas"]["id"]), 1e-30)
summary["mosfet_lombardi_over_ct_ratio_vs_vg"] = {f"{v:.1f}": float(r) for v, r in zip(vgs, ratio) if v >= 0.8}

with (OUT / "comparison.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
for r in rows:
    print(f"{r['model']:38s} {r['quantity']:42s} ref={r['reference']:.4g} ours={r['simtcad']:.4g} err={r['error_pct']:+.2f}%")
print(json.dumps(summary, indent=1))
