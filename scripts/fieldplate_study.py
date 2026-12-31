"""Post-process field-plate off-state runs: lateral field profiles, peak fields, figures.

Usage: PYTHONPATH=src python scripts/fieldplate_study.py <dir with L*_t*_s*.npz>
Writes results/fieldplate/*.png, *.csv.
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

plt.style.use(["science", "ieee", "no-latex"])

DEPTH_NM = 5.0
XG_D = 2.1  # gate drain-side edge [um]
SRC = sys.argv[1] if len(sys.argv) > 1 else "./fp_work"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "fieldplate")
os.makedirs(OUT, exist_ok=True)


def load(path):
    d = np.load(path)
    tag = os.path.basename(path)[:-4]
    p = tag.split("_")
    return d, float(p[0][1:]), float(p[1][1:]), float(p[2][1:])


def lateral(d, vd, depth_nm=DEPTH_NM):
    x, y, ys = d["x"], d["y"], float(d["y_surf"])
    psi = d[f"psi_{vd:g}"]
    Ex = -(psi[:, 1:] - psi[:, :-1]) / np.diff(x)[None, :]
    xm = 0.5 * (x[1:] + x[:-1])
    j = int(np.argmin(np.abs(y - (ys - depth_nm * 1e-7))))
    return xm * 1e4, np.abs(Ex[j])


def sheet(d, vd):
    x, y, ys = d["x"], d["y"], float(d["y_surf"])
    n = d[f"n_{vd:g}"]
    sel = (y <= ys + 1e-12) & (y > ys - 150e-7)
    return x * 1e4, np.trapezoid(n[sel, :], y[sel], axis=0)


def peak_near(xm, e, xc, hw=0.2):
    sel = np.abs(xm - xc) <= hw
    i = np.where(sel)[0][np.argmax(e[sel])]
    return float(e[i]), float(xm[i])


def fp_edge_peak(d, vd, xfp):
    """Peak |E| (magnitude) at the field-plate drain-side edge, searched in the dielectric
    between the semiconductor surface and the plate bottom (corner singularity)."""
    x, y, ys = d["x"], d["y"], float(d["y_surf"])
    psi = d[f"psi_{vd:g}"]
    Ex = -(psi[:, 1:] - psi[:, :-1]) / np.diff(x)[None, :]
    xm = 0.5 * (x[1:] + x[:-1])
    Ey = -(psi[1:, :] - psi[:-1, :]) / np.diff(y)[:, None]
    ym = 0.5 * (y[1:] + y[:-1])
    # interpolate |E| at cell centres
    ex_c = 0.5 * (Ex[:-1, :] + Ex[1:, :])
    ey_c = 0.5 * (Ey[:, :-1] + Ey[:, 1:])
    Em = np.hypot(ex_c, ey_c)
    Xc, Yc = np.meshgrid(xm * 1e4, ym * 1e4)
    ysu = ys * 1e4
    sel = (np.abs(Xc - xfp) <= 0.2) & (Yc > ysu - 0.005) & (Yc < ysu + 0.1 + 0.1)
    return float(Em[sel].max())


cases = {}
for f in sorted(glob.glob(os.path.join(SRC, "L*_t*_s1.npz"))):
    d, L, t, s = load(f)
    cases[(L, t)] = d

rows = []
for (L, t), d in sorted(cases.items()):
    for vd in d["reached"]:
        vd = float(vd)
        xm, e = lateral(d, vd)
        pg, xg = peak_near(xm, e, XG_D)
        if L > 0 and t > 0:
            pf, xf = peak_near(xm, e, XG_D + L, 0.25)
            pfd = fp_edge_peak(d, vd, XG_D + L)
            xs, ns = sheet(d, vd)
            k = int(np.argmin(np.abs(xs - (XG_D + L))))
            ns_edge = float(ns[k])
        else:
            pf = xf = pfd = ns_edge = np.nan
        rows.append(dict(LFP_um=L, t_pass_nm=t, Vd=vd, gate_edge_peak_Vcm=pg, gate_edge_x_um=xg,
                         fp_edge_channel_peak_Vcm=pf, fp_edge_dielectric_peak_Vcm=pfd, ns_at_fp_edge_cm2=ns_edge))

with open(os.path.join(OUT, "peak_fields.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)


def get(L, t, vd, key):
    for r in rows:
        if r["LFP_um"] == L and r["t_pass_nm"] == t and r["Vd"] == vd:
            return r[key]
    return np.nan


# ---- Fig 1: lateral field profiles for several LFP at Vd = 40 V, t = 100 nm ----
VD = 40.0
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for L in [0.0, 0.5, 1.0, 1.5, 2.0]:
    d = cases.get((L, 100.0)) if L > 0 else cases.get((0.0, 100.0))
    if d is None or VD not in [float(v) for v in d["reached"]]:
        continue
    xm, e = lateral(d, VD)
    lab = "no FP" if L == 0 else rf"$L_\mathrm{{FP}}$ = {L:g} $\mu$m"
    ax.plot(xm, e / 1e6, label=lab)
for L in [0.5, 1.0, 1.5, 2.0]:
    ax.axvline(XG_D + L, color="0.7", lw=0.4, ls=":")
ax.axvline(XG_D, color="0.4", lw=0.4, ls="--")
ax.set_xlim(0.8, 5.0)
ax.set_xlabel(r"$x$ ($\mu$m)")
ax.set_ylabel(r"$|E_x|$ at 5 nm below surface (MV/cm)")
ax.set_title(r"$V_G$ = -7 V, $V_D$ = 40 V, SiN 100 nm", fontsize=7)
ax.legend(fontsize=5, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "lateral_field_vs_LFP.png"), dpi=300)
plt.close(fig)

# ---- Fig 1b: profiles at Vd = 30 V (all LFP reached 30 V) ----
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for L in [0.0, 0.5, 1.0, 1.5, 2.0]:
    d = cases.get((L, 100.0))
    if d is None or 30.0 not in [float(v) for v in d["reached"]]:
        continue
    xm, e = lateral(d, 30.0)
    lab = "no FP" if L == 0 else rf"$L_\mathrm{{FP}}$ = {L:g} $\mu$m"
    ax.plot(xm, e / 1e6, label=lab)
ax.axvline(XG_D, color="0.4", lw=0.4, ls="--")
ax.set_xlim(0.8, 5.0)
ax.set_xlabel(r"$x$ ($\mu$m)")
ax.set_ylabel(r"$|E_x|$ at 5 nm below surface (MV/cm)")
ax.set_title(r"$V_G$ = -7 V, $V_D$ = 30 V, SiN 100 nm", fontsize=7)
ax.legend(fontsize=5, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "lateral_field_vs_LFP_vd30.png"), dpi=300)
plt.close(fig)

# ---- Fig 2: profiles for passivation thickness, LFP = 1 um ----
fig, ax = plt.subplots(figsize=(3.5, 2.6))
xm, e = lateral(cases[(0.0, 100.0)], VD)
ax.plot(xm, e / 1e6, "k--", label="no FP")
for t in [50.0, 100.0, 200.0, 400.0]:
    d = cases.get((1.0, t))
    if d is None or VD not in [float(v) for v in d["reached"]]:
        continue
    xm, e = lateral(d, VD)
    ax.plot(xm, e / 1e6, label=rf"$t_\mathrm{{SiN}}$ = {t:g} nm")
ax.axvline(XG_D, color="0.4", lw=0.4, ls="--")
ax.axvline(XG_D + 1.0, color="0.7", lw=0.4, ls=":")
ax.set_xlim(0.8, 5.0)
ax.set_xlabel(r"$x$ ($\mu$m)")
ax.set_ylabel(r"$|E_x|$ at 5 nm below surface (MV/cm)")
ax.set_title(r"$L_\mathrm{FP}$ = 1 $\mu$m, $V_G$ = -7 V, $V_D$ = 40 V", fontsize=7)
ax.legend(fontsize=5, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "lateral_field_vs_thickness.png"), dpi=300)
plt.close(fig)

# ---- Fig 3: peak fields vs LFP ----
fig, ax = plt.subplots(figsize=(3.5, 2.6))
Ls = [0.0, 0.5, 1.0, 1.5, 2.0]
for vd, mk in [(20.0, "o"), (30.0, "s"), (40.0, "^")]:
    g = [get(L, 100.0, vd, "gate_edge_peak_Vcm") / 1e6 for L in Ls]
    ax.plot(Ls, g, marker=mk, ms=3, label=rf"gate edge, $V_D$ = {vd:g} V")
fp = [get(L, 100.0, 40.0, "fp_edge_channel_peak_Vcm") / 1e6 for L in Ls]
ax.plot(Ls[1:], fp[1:], marker="x", ms=3, ls="--", label=r"FP edge (channel), $V_D$ = 40 V")
ax.set_xlabel(r"$L_\mathrm{FP}$ ($\mu$m)")
ax.set_ylabel("peak lateral field (MV/cm)")
ax.set_title("SiN 100 nm, $V_G$ = -7 V", fontsize=7)
ax.legend(fontsize=5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "peak_field_vs_LFP.png"), dpi=300)
plt.close(fig)

# ---- Fig 4: peak fields vs passivation thickness ----
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ts = [50.0, 100.0, 200.0, 400.0]
for vd, mk in [(20.0, "o"), (30.0, "s"), (40.0, "^")]:
    g = [get(1.0, t, vd, "gate_edge_peak_Vcm") / 1e6 for t in ts]
    ax.plot(ts, g, marker=mk, ms=3, label=rf"gate edge, $V_D$ = {vd:g} V")
fp = [get(1.0, t, 40.0, "fp_edge_channel_peak_Vcm") / 1e6 for t in ts]
ax.plot(ts, fp, marker="x", ms=3, ls="--", label=r"FP edge (channel), $V_D$ = 40 V")
ax.axhline(get(0.0, 100.0, 40.0, "gate_edge_peak_Vcm") / 1e6, color="k", lw=0.5, ls=":", label=r"no FP, $V_D$ = 40 V")
ax.set_xlabel("SiN passivation thickness (nm)")
ax.set_ylabel("peak lateral field (MV/cm)")
ax.set_title(r"$L_\mathrm{FP}$ = 1 $\mu$m, $V_G$ = -7 V", fontsize=7)
ax.legend(fontsize=5, loc="center", bbox_to_anchor=(0.62, 0.42))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "peak_field_vs_thickness.png"), dpi=300)
plt.close(fig)

for r in rows:
    if r["Vd"] in (20.0, 30.0, 40.0):
        print("L=%g t=%g Vd=%g gate=%.3e fp_ch=%.3e fp_diel=%.3e ns_fp_edge=%.2e" % (
            r["LFP_um"], r["t_pass_nm"], r["Vd"], r["gate_edge_peak_Vcm"], r["fp_edge_channel_peak_Vcm"],
            r["fp_edge_dielectric_peak_Vcm"], r["ns_at_fp_edge_cm2"]))
