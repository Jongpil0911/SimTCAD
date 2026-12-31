"""Tunneling validation: Zener BV vs doping, Kane analytic reverse I-V, FN gate leakage, Hurkx TAT.

Outputs results/tunneling_validation/ (CSV tables, JSON summary, SciencePlots IEEE figures at 300 DPI).
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from simtcad.constants import MaterialParams, Q_E  # noqa: E402
from simtcad.device.breakdown import build_abrupt_junction, sze_gibbons_bv  # noqa: E402
from simtcad.device.impact_solver import enable_impact_ionization  # noqa: E402
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig  # noqa: E402
from simtcad.device.tunneling import (  # noqa: E402
    KANE_SI_DIRECT,
    KANE_SI_INDIRECT,
    FNParams,
    HurkxTATParams,
    SchenkParams,
    fn_constants,
    fowler_nordheim_current,
    hurkx_gamma,
    kane_rate,
    oxide_tunnel_current,
    schenk_rate,
)
from simtcad.device.tunneling_deck import gate_tunneling_current  # noqa: E402
from simtcad.device.tunneling_solver import enable_tunneling, tunneling_terms  # noqa: E402
from simtcad.geom.mesh2d import build_mosfet_2d  # noqa: E402

OUT = ROOT / "results" / "tunneling_validation"
OUT.mkdir(parents=True, exist_ok=True)
EPS_SI = 11.7 * 8.8541878128e-14
NI = 1.0e10
EG = 1.12
JC = 0.5  # primary breakdown current-density criterion [A/cm^2]


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scienceplots  # noqa: F401
    plt.style.use(["science", "ieee"])
    plt.rcParams["text.usetex"] = False
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    if "Times New Roman" not in available and "Times" not in available and "Tinos" in available:
        plt.rcParams["font.serif"] = ["Tinos"] + list(plt.rcParams["font.serif"])
    return plt


def height(mesh):
    return float(mesh.y[-1] - mesh.y[0])


def kane_analytic_current(Na, Nd, Vr, prm=KANE_SI_INDIRECT):
    """Kane local generation integrated over the analytic abrupt-junction field (D = -1)."""
    vt = 0.02585
    Vbi = vt * np.log(Na * Nd / NI ** 2)
    V = Vbi + Vr
    W = np.sqrt(2 * EPS_SI * V / Q_E * (1 / Na + 1 / Nd))
    Emax = 2 * V / W
    xp = W * Nd / (Na + Nd)
    xn = W * Na / (Na + Nd)

    def g(x):
        E = Emax * (1 - abs(x) / (xp if x < 0 else xn))
        return float(kane_rate(np.array([E]), prm)[0][0])

    return Q_E * (quad(g, -xp, 0, limit=300)[0] + quad(g, 0, xn, limit=300)[0]), Emax


DOPINGS = [1e17, 2e17, 3e17, 5e17, 1e18, 2e18, 3e18, 5e18, 1e19]
MODES = ("ii", "ii+btbt", "btbt")
J_LOW = 1.0e-3  # low-current onset criterion [A/cm^2]; primary criterion is JC
DRIVE = "grad_quasi_fermi"


def junction_mesh(Na, Nd, L_um=1.0, nx=260, ny=3):
    """Symmetric graded mesh, refined on both sides of an abrupt junction."""
    from simtcad.geom.mesh2d import Contact, Mesh2D, RegionType

    L = L_um * 1e-4
    t = np.linspace(0.0, 1.0, nx // 2 + 1)
    scale = 3.0e-8  # 0.3 nm
    d = scale * np.sinh(t * np.arcsinh(L / scale))
    x = L + np.concatenate([-d[:0:-1], d])
    y = np.linspace(0.0, 0.2e-4, ny)
    X, _ = np.meshgrid(x, y)
    net = np.where(X < L - 1e-12, -Na, Nd)
    nxn = x.size
    return Mesh2D(
        x=x, y=y,
        cell_region=np.full((ny - 1, nxn - 1), RegionType.SILICON, dtype=np.int32),
        net_doping=net, total_doping=np.abs(net),
        contacts={
            "anode": Contact("anode", "ohmic", np.array([iy * nxn for iy in range(ny)])),
            "cathode": Contact("cathode", "ohmic", np.array([iy * nxn + nxn - 1 for iy in range(ny)])),
        },
    )


def err_pct(a, b):
    return float(100.0 * (a - b) / b) if np.isfinite(a) and np.isfinite(b) and b != 0 else float("nan")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def doping_label(N):
    e = int(np.floor(np.log10(N) + 1e-9))
    m = N / 10.0 ** e
    if abs(m - 1) < 1e-9:
        return r"$10^{%d}$" % e
    return r"$%g\times10^{%d}$" % (m, e)


def savefig(plt, fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)


def sweep(mesh, modes, vmax=80.0, drive=DRIVE):
    """Adaptive reverse sweep; every current-threshold crossing is refined."""
    from simtcad.device.breakdown import _restore, _state
    from simtcad.device.impact import ImpactIonizationModel

    s = DeviceSolver2D(mesh, config=SolverConfig(max_newton_iter=80))
    s.solve_equilibrium()
    if "btbt" in modes:
        enable_tunneling(s, btbt="kane_indirect")
    if "ii" in modes:
        enable_impact_ionization(s, ImpactIonizationModel("okuto_crowell", driving_force=drive))
    H = height(mesh)

    def attempt(v):
        r = s.solve_bias({"anode": -float(v), "cathode": 0.0})
        if not r.converged:
            return None
        for attr in ("_tunneling_error", "_impact_error"):
            if getattr(s, attr, None):
                raise RuntimeError(f"{attr}: {getattr(s, attr)}")
        ja = abs(float(r.currents["anode"])) / H
        jc = abs(float(r.currents["cathode"])) / H
        return dict(v=float(v), j=ja, jc=jc, it=int(r.iterations), state=_state(s))

    first = attempt(0.0)
    if first is None:
        raise RuntimeError("zero-bias point failed")
    cur = first
    points = [cur]
    thresholds = {J_LOW: None, JC: None}
    v, step = 0.0, 0.1
    status = "target"
    for _ in range(600):
        if v >= vmax - 1e-12:
            break
        target = min(vmax, v + step)
        nxt = attempt(target)
        if nxt is None:
            _restore(s, cur["state"])
            step *= 0.5
            if step < 2e-3:
                status = "stall"
                if "ii" in modes and v >= 1.0:
                    early = [q["j"] for q in points if 0 < q["v"] <= max(0.5, 0.3 * v)]
                    plateau = float(np.median(early)) if early else 0.0
                    if cur["j"] >= 1e-6 and cur["j"] >= 50 * plateau:
                        # The voltage sweep cannot cross this sharp avalanche
                        # knee. Report the knee only as a flagged estimate.
                        status = "avalanche_knee"
                        for th in thresholds:
                            if thresholds[th] is None:
                                thresholds[th] = dict(v=float(v), e_max=float("nan"))
                break
            continue
        crossed = False
        for th in thresholds:
            if thresholds[th] is None and nxt["j"] >= th:
                crossed = True
                lo, hi = cur, nxt
                if cur["j"] >= th:
                    thresholds[th] = dict(v=cur["v"], e_max=float("nan"))
                    continue
                for k in range(40):
                    if hi["v"] - lo["v"] <= max(0.001, 0.001 * hi["v"]):
                        break
                    l0, l1, lt = np.log(max(lo["j"], 1e-300)), np.log(max(hi["j"], 1e-300)), np.log(th)
                    f = (lt - l0) / (l1 - l0) if l1 != l0 else 0.5
                    f = 0.5 if k % 3 == 2 else float(np.clip(f, 0.05, 0.95))
                    mid = lo["v"] + f * (hi["v"] - lo["v"])
                    _restore(s, lo["state"])
                    m = attempt(mid)
                    if m is not None and m["j"] < th:
                        lo = m
                        points.append(m)
                    elif m is not None:
                        hi = m
                        points.append(m)
                    else:
                        hi = dict(hi, v=float(mid))
                l0, l1 = np.log(max(lo["j"], 1e-300)), np.log(max(hi["j"], 1e-300))
                f = (np.log(th) - l0) / (l1 - l0) if l1 != l0 else 0.5
                vb = float(lo["v"] + np.clip(f, 0, 1) * (hi["v"] - lo["v"]))
                _restore(s, lo["state"])
                psi = np.asarray(s.psi).ravel()[:mesh.x.size]
                em = float(np.max(np.abs(np.diff(psi) / np.diff(mesh.x))))
                thresholds[th] = dict(v=vb, e_max=em, bracket=float(hi["v"] - lo["v"]))
        points.append(nxt)
        _restore(s, nxt["state"])
        cur, v = nxt, target
        if thresholds[JC] is not None:
            status = "compliance"
            break
        max_step = min(2.0, max(0.2, 0.12 * v))
        if cur["it"] <= 8 and not crossed:
            step = min(step * 1.5, max_step)
        elif cur["it"] > 30:
            step = max(step * 0.5, 1e-4)
        step = min(step, max_step)
    else:
        status = "max_points"
    points = sorted(points, key=lambda p: p["v"])
    mismatch = [abs(p["j"] - p["jc"]) / max(p["j"], p["jc"]) for p in points
                if max(p["j"], p["jc"]) > 1e-6]
    return dict(
        V=[p["v"] for p in points], J=[p["j"] for p in points],
        bv=thresholds[JC]["v"] if thresholds[JC] else float("nan"),
        bv_low=thresholds[J_LOW]["v"] if thresholds[J_LOW] else float("nan"),
        e_max=thresholds[JC]["e_max"] if thresholds[JC] else float("nan"),
        status=status, last_v=float(cur["v"]),
        mismatch=float(max(mismatch)) if mismatch else 0.0,
    )


def analytic_tunnel_bv(Na, Nd, jc=JC):
    from scipy.optimize import brentq

    def f(v):
        j = kane_analytic_current(Na, Nd, v)[0]
        return np.log(max(j, 1e-300) / jc)

    if f(0.001) > 0:
        return 0.0
    if f(200.0) < 0:
        return float("nan")
    return float(brentq(f, 0.001, 200.0, xtol=1e-5))


def bv_run(task):
    kind, N, modes = task
    t0 = time.time()
    Na = 1e19 if kind == "p+n" else N
    mesh = junction_mesh(Na, N)
    r = sweep(mesh, modes)
    r["drive"] = DRIVE if "ii" in modes else "none"
    r["primary_status"] = r["status"]
    r.update(kind=kind, N=N, modes=modes, elapsed_s=time.time() - t0)
    return r


def run_file(kind, N, modes):
    return OUT / "bv_runs" / f"{kind.replace('+', 'p')}_{N:.0e}_{modes.replace('+', '_')}.json"


def serializable(o):
    if isinstance(o, dict):
        return {k: serializable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [serializable(v) for v in o]
    if isinstance(o, np.ndarray):
        return serializable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.generic):
        return o.item()
    return o


def dump_json(path, data):
    path.write_text(json.dumps(serializable(data), indent=2))


def load_run(kind, N, modes):
    r = json.loads(run_file(kind, N, modes).read_text())
    for k in ("bv", "bv_low", "e_max"):
        if r[k] is None:
            r[k] = float("nan")
    return r


def part_bv(summary, kind=None, workers=6, refresh=False):
    from multiprocessing import get_context

    (OUT / "bv_runs").mkdir(exist_ok=True)
    kinds = (kind,) if kind else ("p+n", "p+n+")
    tasks = [(k, N, m) for k in kinds for N in DOPINGS for m in MODES
             if refresh or not run_file(k, N, m).exists()]

    def save(r):
        dump_json(run_file(r["kind"], r["N"], r["modes"]), r)
        print(f'{r["kind"]:5s} {r["N"]:.0e} {r["modes"]:8s} BV={r["bv"]:.4f} '
              f'BV(1 mA/cm2)={r["bv_low"]:.4f} {r["status"]} last={r["last_v"]:.3f} '
              f'{r["elapsed_s"]:.1f}s', flush=True)

    if workers <= 1:
        for task in tasks:
            save(bv_run(task))
    elif tasks:
        with get_context("fork").Pool(workers) as pool:
            for r in pool.imap_unordered(bv_run, tasks):
                save(r)
    if all(run_file(k, N, m).exists() for k in ("p+n", "p+n+") for N in DOPINGS for m in MODES):
        plot_bv(summary)


def plot_bv(summary):
    from simtcad.device.breakdown import abrupt_bv_analytic

    rows, curves = [], {}
    for kind in ("p+n", "p+n+"):
        for N in DOPINGS:
            Na = 1e19 if kind == "p+n" else N
            Neff = Na * N / (Na + N)
            res = {m: load_run(kind, N, m) for m in MODES}
            for m in MODES:
                curves[(kind, N, m)] = (np.array(res[m]["V"]), np.array(res[m]["J"]))
            b0, b1, b2 = (res[m]["bv"] for m in MODES)
            sg = float(sze_gibbons_bv(Neff))
            vbi = 0.02585199 * np.log(Na * N / NI ** 2)
            aval = float(abrupt_bv_analytic(N, model="okuto_crowell", Na=Na, vbi=vbi)["bv"])
            ta = analytic_tunnel_bv(Na, N)
            regime = "tunneling" if b1 < 4 * EG else ("avalanche" if b1 > 6 * EG else "mixed")
            rows.append(dict(
                junction=kind, N=N, Na=Na, Neff=Neff,
                bv_avalanche=b0, bv_avalanche_btbt=b1, bv_btbt_only=b2,
                bv_low_avalanche=res["ii"]["bv_low"],
                bv_low_avalanche_btbt=res["ii+btbt"]["bv_low"],
                bv_low_btbt_only=res["btbt"]["bv_low"],
                bv_sze_gibbons=sg, bv_avalanche_integral=aval, bv_kane_analytic=ta,
                err_avalanche_vs_sg_pct=err_pct(b0, sg), err_btbt_vs_sg_pct=err_pct(b1, sg),
                err_avalanche_vs_integral_pct=err_pct(b0, aval),
                err_btbt_only_vs_kane_pct=err_pct(b2, ta),
                btbt_reduction_pct=err_pct(b1, b0),
                e_max_combined=res["ii+btbt"]["e_max"],
                expected_regime_from_bv=regime if np.isfinite(b1) else "",
                status_ii=res["ii"]["status"], status_ii_btbt=res["ii+btbt"]["status"],
                status_btbt=res["btbt"]["status"],
                last_v_ii=res["ii"]["last_v"],
                drive_ii=res["ii"]["drive"], drive_ii_btbt=res["ii+btbt"]["drive"],
            ))
    write_csv(OUT / "zener_bv_table.csv", rows)
    summary["bv"] = rows
    summary["bv_settings"] = dict(JC_A_per_cm2=JC, J_low_A_per_cm2=J_LOW, driving_force=DRIVE,
                                  L_each_side_um=1.0, nx=260)

    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, kind in zip(axes, ("p+n", "p+n+")):
        rr = [r for r in rows if r["junction"] == kind]
        N = [r["N"] for r in rr]
        ax.axhspan(4 * EG, 6 * EG, color="0.9", lw=0)
        ax.loglog(N, [r["bv_avalanche"] for r in rr], "o-", ms=3, label="avalanche only")
        ax.loglog(N, [r["bv_avalanche_btbt"] for r in rr], "s--", ms=3, label="avalanche + BTBT")
        ax.loglog(N, [r["bv_btbt_only"] for r in rr], "^-.", ms=3, label="BTBT only")
        ax.loglog(N, [r["bv_sze_gibbons"] for r in rr], "k:", label="Sze-Gibbons (extrapolated)")
        ax.loglog(N, [r["bv_kane_analytic"] for r in rr], "x", ms=3, color="0.3", label="analytic Kane")
        ax.set_xlabel(r"$N_D$ (cm$^{-3}$)")
        ax.set_ylabel(r"$BV$ (V)")
        ax.set_title(r"p$^+$n ($N_A=10^{19}$ cm$^{-3}$)" if kind == "p+n" else r"symmetric p$^+$n$^+$")
        ax.legend(fontsize=5)
    savefig(plt, fig, "zener_bv_vs_doping.png")

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    labels = {"ii": "avalanche only", "ii+btbt": "avalanche + BTBT", "btbt": "BTBT only"}
    for ax, N in zip(axes, (1e17, 1e18, 5e18)):
        for modes, ls in (("ii", "-"), ("ii+btbt", "--"), ("btbt", ":")):
            V, J = curves[("p+n+", N, modes)]
            ax.semilogy(V, np.maximum(J, 1e-12), ls, label=labels[modes])
        ax.axhline(JC, color="gray", lw=0.6)
        ax.axhline(J_LOW, color="gray", lw=0.6, ls="--")
        ax.set_ylim(1e-10, 2)
        ax.set_xlabel("reverse voltage (V)")
        ax.set_title("symmetric, " + doping_label(N) + r" cm$^{-3}$")
    axes[0].set_ylabel(r"$J$ (A/cm$^2$)")
    axes[0].legend(fontsize=5, loc="lower right")
    savefig(plt, fig, "zener_reverse_iv_mechanisms.png")


def part_kane(summary):
    from simtcad.device.tunneling_solver import _vol

    rows, data = [], {}
    for N in (1e18, 2e18, 5e18, 1e19):
        for model in ("kane_indirect", "schenk"):
            mesh = junction_mesh(N, N, L_um=0.3, nx=260)
            H = height(mesh)
            s = DeviceSolver2D(mesh, MaterialParams(), SolverConfig(enable_auger=True))
            s.solve_equilibrium()
            enable_tunneling(s, btbt=model)
            prev = 0.0
            Vs, Js, Ja = [], [], []
            for V in np.arange(0.25, 3.01, 0.25):
                r = s._solve_bias_adaptive("anode", -prev, -float(V), {"anode": 0.0, "cathode": 0.0})
                if not r.converged:
                    raise RuntimeError(f"Kane sweep failed: N={N:g}, model={model}, V={V:g}")
                prev = float(V)
                a, em = kane_analytic_current(N, N, float(V))
                t = tunneling_terms(s, s.psi, s.n, s.p, False)
                vol = _vol(s)
                active = ~s.ohmic_node_mask[s.si_nodes]
                gen = float(-Q_E * np.sum((vol * t["R"])[active]) / H)
                full = float(Q_E * np.sum((vol * t["S"])[active]) / H)
                E = t["E"]
                if model == "kane_indirect":
                    ref = 3.29e15 * np.power(np.maximum(E, 1e-300), 2.5) * np.exp(-2.38e7 / np.maximum(E, 1e-300))
                else:
                    ref = np.full_like(E, np.nan)
                im = int(np.argmax(E))
                rows.append(dict(
                    N=N, model=model, Vr=float(V), J_sim=abs(r.currents["anode"]) / H,
                    J_btbt_integrated=gen, J_btbt_full_generation=full, J_kane_analytic=a,
                    err_btbt_vs_kane_pct=err_pct(gen, a),
                    err_full_vs_kane_pct=err_pct(full, a),
                    Emax_sim=float(E[im]), Emax_analytic=float(em),
                    err_Emax_pct=err_pct(float(E[im]), float(em)),
                    G_at_Emax=float(t["S"][im]), G_reference=float(ref[im]),
                    err_G_pct=err_pct(float(t["S"][im]), float(ref[im])),
                    effective_D=gen / full if full > 0 else float("nan"),
                    converged=bool(r.converged)))
                Vs.append(float(V)); Js.append(gen); Ja.append(a)
            data[(N, model)] = (np.array(Vs), np.array(Js), np.array(Ja))
    write_csv(OUT / "zener_kane_iv_table.csv", rows)
    summary["kane_iv"] = rows

    plt = style()
    labels_line = ["-", "--", "-.", ":"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for i, N in enumerate((1e18, 2e18, 5e18, 1e19)):
        V, J, Ja = data[(N, "kane_indirect")]
        line, = axes[0].semilogy(V, Ja, labels_line[i], label=doping_label(N))
        axes[0].semilogy(V, np.maximum(J, 1e-30), "o", ms=2.5, mfc="none", color=line.get_color())
        _, S, _ = data[(N, "schenk")]
        axes[0].semilogy(V, np.maximum(S, 1e-30), "x", ms=2.5, color=line.get_color())
        axes[1].plot(V, 100 * (J / Ja - 1), labels_line[i], color=line.get_color(), label=doping_label(N))
    axes[0].plot([], [], "ko", ms=2.5, mfc="none", label="DD indirect")
    axes[0].plot([], [], "kx", ms=2.5, label="DD Schenk")
    axes[0].set_ylim(1e-10, 1e3)
    axes[0].set_ylabel(r"BTBT current $J$ (A/cm$^2$)")
    axes[0].set_title("lines: analytic depletion field")
    axes[1].axhline(0, color="gray", lw=0.6)
    axes[1].set_ylabel("indirect BTBT error (%)")
    for ax in axes:
        ax.set_xlabel("reverse voltage (V)")
        ax.legend(fontsize=5, ncol=2)
    savefig(plt, fig, "zener_iv_vs_kane_analytic.png")

    # Local generation rates and mesh convergence.
    E = np.logspace(5.5, 6.5, 120)
    rate_rows = []
    plt = style()
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    g = kane_rate(E, KANE_SI_INDIRECT)[0]
    gd = kane_rate(E, KANE_SI_DIRECT)[0]
    gs = schenk_rate(E, SchenkParams())[0]
    ax.loglog(E / 1e6, g, label="indirect Kane")
    ax.loglog(E / 1e6, gs, "--", label="simplified Schenk")
    ax.loglog(E / 1e6, gd, "-.", label="direct Kane")
    Es = np.array([3e5, 5e5, 7.5e5, 1e6, 1.5e6, 2e6, 3e6])
    refs = np.array([3.29e15 * math.sqrt(float(e) ** 5) * math.exp(-2.38e7 / float(e)) for e in Es])
    vals = kane_rate(Es, KANE_SI_INDIRECT)[0]
    for e, val, ref in zip(Es, vals, refs):
        rate_rows.append(dict(E_V_per_cm=float(e), G_indirect=float(val), G_reference=float(ref),
                              err_pct=err_pct(float(val), float(ref)),
                              G_direct=float(kane_rate(np.array([e]), KANE_SI_DIRECT)[0][0]),
                              G_schenk=float(schenk_rate(np.array([e]), SchenkParams())[0][0])))
    ax.loglog(Es / 1e6, refs, "ko", ms=2.5, mfc="none", label="independent formula")
    ax.set_ylim(1e5, 1e32)
    ax.set_xlabel(r"$E$ (MV/cm)")
    ax.set_ylabel(r"$G_0$ (cm$^{-3}$ s$^{-1}$)")
    ax.legend(fontsize=6)
    savefig(plt, fig, "kane_rate_vs_field.png")
    write_csv(OUT / "kane_rate_table.csv", rate_rows)
    summary["kane_rate"] = rate_rows

def part_mesh(summary):
    mesh_rows = []
    cases = [("p+n", 1e19, 1e17, "ii"), ("p+n", 1e19, 1e17, "ii+btbt"),
             ("p+n+", 5e18, 5e18, "btbt"), ("p+n+", 1e19, 1e19, "ii+btbt")]
    for kind, Na, Nd, modes in cases:
        res = []
        for nx in (130, 260, 520):
            r = sweep(junction_mesh(Na, Nd, nx=nx), modes)
            res.append(r)
        for nx, r in zip((130, 260, 520), res):
            mesh_rows.append(dict(junction=kind, N=Nd, modes=modes, nx=nx, bv=r["bv"],
                                  status=r["status"],
                                  err_vs_finest_pct=err_pct(r["bv"], res[-1]["bv"])))
    write_csv(OUT / "bv_mesh_convergence.csv", mesh_rows)
    summary["mesh_convergence"] = mesh_rows


def fn_reference(E_cm, t_ox_cm=None):
    """Independent SI evaluation of the Lenzlinger-Snow FN expression.

    For a trapezoidal barrier the transmission exponent is obtained by
    numerical integration of the WKB barrier integral.
    """
    q = 1.602176634e-19
    h = 6.62607015e-34
    hbar = h / (2 * math.pi)
    m0 = 9.1093837139e-31
    m = 0.42 * m0
    phi = 3.15 * q
    E = abs(float(E_cm)) * 100.0
    if E == 0:
        return 0.0
    prefactor = q ** 3 / (8 * math.pi * h * phi) * (m0 / m) * E ** 2
    length = phi / (q * E)
    if t_ox_cm is not None:
        length = min(length, t_ox_cm / 100.0)
    integral = quad(lambda x: math.sqrt(max(0.0, 2 * m * (phi - q * E * x))),
                    0.0, length, epsabs=0, epsrel=1e-11)[0]
    return float(prefactor * math.exp(-2.0 / hbar * integral) / 1e4)


def part_fn(summary):
    rows, curves = [], {}
    for tox in (5.0, 7.0, 10.0):
        mesh = build_mosfet_2d(t_ox_nm=tox, workfunction_shift=-0.56)
        s = DeviceSolver2D(mesh, MaterialParams(), SolverConfig())
        s.solve_equilibrium()
        prev = 0.0
        out = []
        for Vg in np.arange(1.0, 10.01, 0.5):
            r = s._solve_bias_adaptive("gate", prev, float(Vg),
                                       {"gate": 0.0, "drain": 0.0, "source": 0.0, "bulk": 0.0})
            if not r.converged:
                raise RuntimeError(f"FN sweep failed: tox={tox:g}, Vg={Vg:g}")
            prev = float(Vg)
            g = gate_tunneling_current(mesh, r.psi)
            mid = len(g["x"]) // 2
            E = float(g["E_ox"][mid])
            J = float(abs(g["J"][mid]))
            triangular = E * tox * 1e-7 >= 3.15
            ref_fn = fn_reference(E)
            ref = ref_fn if triangular else fn_reference(E, tox * 1e-7)
            rows.append(dict(t_ox_nm=tox, Vg=float(Vg), E_ox=E, V_ox=abs(E) * tox * 1e-7,
                             regime="FN" if triangular else "direct", J_post=J,
                             J_reference=ref, J_FN_formula=ref_fn, err_pct=err_pct(J, ref)))
            out.append((float(Vg), abs(E), J, ref_fn))
        curves[tox] = np.array(out).T
    write_csv(OUT / "fn_gate_leakage_table.csv", rows)
    summary["fn"] = rows
    A, B = fn_constants(3.15, 0.42)
    summary["fn_constants"] = dict(A=A, B=B)

    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    Eg = np.linspace(3.15e6, 2e7, 120)
    axes[0].semilogy(Eg / 1e6, [fn_reference(e) for e in Eg], "k--", lw=0.8, label="analytic FN")
    axes[1].semilogy(1e6 / Eg, [fn_reference(e) / e ** 2 for e in Eg], "k--", lw=0.8, label="analytic FN")
    for (tox, (Vg, E, J, Jfn)), mk in zip(curves.items(), ("o", "s", "^")):
        mask = E * tox * 1e-7 > 3.15
        line, = axes[0].semilogy(E[mask] / 1e6, J[mask], mk, ms=3, mfc="none",
                                 label=rf"$t_{{ox}}={tox:.0f}$ nm")
        axes[1].semilogy(1e6 / E[mask], J[mask] / E[mask] ** 2, mk, ms=3, mfc="none",
                         color=line.get_color(), label=rf"$t_{{ox}}={tox:.0f}$ nm")
    axes[0].axvline(10, color="gray", lw=0.6, ls=":")
    axes[0].set_xlabel(r"$E_{ox}$ (MV/cm)")
    axes[0].set_ylabel(r"$J_G$ (A/cm$^2$)")
    axes[1].set_xlabel(r"$1/E_{ox}$ (cm/MV)")
    axes[1].set_ylabel(r"$J_G/E_{ox}^2$ (A/V$^2$)")
    for ax in axes:
        ax.legend(fontsize=6)
    savefig(plt, fig, "fn_gate_leakage.png")


def part_tat(summary):
    rows = []
    curves = {}
    for N in (1e16, 1e17, 5e17):
        res = {}
        for tat in (False, True):
            mesh = build_abrupt_junction(Na=1e18, Nd=N, Lp_um=0.5, Ln_um=None, nx=240)
            H = height(mesh)
            s = DeviceSolver2D(mesh, MaterialParams(), SolverConfig())
            s.solve_equilibrium()
            if tat:
                enable_tunneling(s, btbt=None, tat=True)
            prev = 0.0
            out = []
            for V in np.arange(0.5, 20.01, 0.5):
                r = s._solve_bias_adaptive("anode", -prev, -float(V), {"anode": 0.0, "cathode": 0.0})
                if not r.converged:
                    break
                prev = float(V)
                if tat:
                    t = tunneling_terms(s, s.psi, s.n, s.p, False)
                    g, em = float(t["gamma"].max()), float(t["E"].max())
                else:
                    g, em = 0.0, float("nan")
                out.append((float(V), abs(r.currents["anode"]) / H, g, em))
            res[tat] = out
        for a, b in zip(res[False], res[True]):
            rows.append(dict(Nd=N, Vr=a[0], J_srh=a[1], J_tat=b[1], enhancement=b[1] / a[1],
                             gamma_max=b[2], E_max=b[3]))
        curves[N] = res
    with (OUT / "tat_leakage_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary["tat"] = rows
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for N, res in curves.items():
        a = np.array(res[False]); b = np.array(res[True])
        line, = axes[0].semilogy(a[:, 0], a[:, 1], "--", label=doping_label(N) + " SRH")
        axes[0].semilogy(b[:, 0], b[:, 1], "-", color=line.get_color(), label=doping_label(N) + " SRH+TAT")
        axes[1].semilogy(b[:, 0], b[:, 1] / a[:, 1], "-", color=line.get_color(), label=doping_label(N))
    axes[0].set_xlabel("reverse voltage (V)")
    axes[0].set_ylabel(r"$J$ (A/cm$^2$)")
    axes[0].legend(fontsize=4.5)
    axes[1].set_xlabel("reverse voltage (V)")
    axes[1].set_ylabel(r"$J_{TAT}/J_{SRH}$")
    axes[1].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(OUT / "tat_reverse_leakage.png", dpi=300)
    plt.close(fig)

    # Gamma vs field
    E = np.logspace(4, 6.3, 60)
    G, _ = hurkx_gamma(E, HurkxTATParams())
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.loglog(E, G)
    ax.set_xlabel(r"$E$ (V/cm)")
    ax.set_ylabel(r"$\Gamma$")
    fig.tight_layout()
    fig.savefig(OUT / "hurkx_gamma_vs_field.png", dpi=300)
    plt.close(fig)




def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", nargs="?", default="all",
                    choices=["all", "bv", "bv-plot", "kane", "mesh", "fn", "tat"])
    ap.add_argument("--junction", choices=["p+n", "p+n+"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--refresh", action="store_true", help="recompute saved BV sweeps")
    args = ap.parse_args()
    t0 = time.time()
    summary = {}
    parts = {
        "bv": lambda sm: part_bv(sm, kind=args.junction, workers=args.workers, refresh=args.refresh),
        "bv-plot": plot_bv, "kane": part_kane, "mesh": part_mesh, "fn": part_fn, "tat": part_tat,
    }
    for name, fn in parts.items():
        if args.part == name or (args.part == "all" and name != "bv-plot"):
            fn(summary)
    summary["elapsed_s"] = time.time() - t0
    name = "bv" if args.part == "bv-plot" else args.part
    if "bv" in summary or name != "bv":
        dump_json(OUT / f"summary_{name}.json", summary)
    print("done", summary["elapsed_s"])


if __name__ == "__main__":
    main()
