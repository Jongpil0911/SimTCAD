"""Validation and figure generation for DEVSIM-ported features in SimTCAD.

SPDX-License-Identifier: Apache-2.0

Generates:
  - docs/figures/devsim_unstructured_validation.png (300 DPI, analytic/structured validated)
  - docs/figures/devsim_precision_and_symbolic.png  (300 DPI, analytic/exact validated)
  - results/unvalidated/devsim_port/devsim_diode_crosscheck.png (solver cross-check, NOT lit validation)
  - results/unvalidated/devsim_port/gan_fp_mesh_convergence.png (unvalidated GaN FP mesh study)
  - results/unvalidated/devsim_port/summary.json
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay

from simtcad.constants import Q_E
from simtcad.materials import silicon_material, sio2_material, gan_material, sin_material
from simtcad.materials_sic import sic4h_material
from simtcad.geom.mesh2d import Mesh2D, Contact, RegionType
from simtcad.geom.gmsh_mesh2d import (
    UnstructuredMesh2D,
    load_gmsh_msh,
    write_gmsh_msh_v2,
    make_unstructured_rect_mesh,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.unstructured_solver2d import UnstructuredSolver2D, UnstructuredSolverConfig
from simtcad.device.symbolic_model import symbolic_srh_model
from simtcad.device.extended_precision import ExtendedPrecisionDiode1D
from simtcad.device.devsim_backend import is_devsim_available, run_devsim_pn_diode_1d

plt.style.use(["science", "ieee", "no-latex"])

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "docs" / "figures"
UNVAL_DIR = REPO / "results" / "unvalidated" / "devsim_port"
FIG_DIR.mkdir(parents=True, exist_ok=True)
UNVAL_DIR.mkdir(parents=True, exist_ok=True)

summary: dict = {}

# =========================================================================
# 1. PN Diode: Structured vs Gmsh Unstructured (regular + jittered Delaunay) vs Analytic
# =========================================================================
L = 2.0e-4
W = 0.5e-4
nx, ny = 61, 7
x = np.linspace(0.0, L, nx)
y = np.linspace(0.0, W, ny)
Na_val, Nd_val = 1.0e17, 1.0e16
mat_si = silicon_material()

X, Y = np.meshgrid(x, y)
Na_2d = np.where(X < 0.5 * L, Na_val, 0.0)
Nd_2d = np.where(X >= 0.5 * L, Nd_val, 0.0)
left_idx = np.arange(ny) * nx
right_idx = np.arange(ny) * nx + (nx - 1)

mesh_s = Mesh2D(
    x=x, y=y,
    cell_region=np.full((ny - 1, nx - 1), int(RegionType.SILICON), dtype=np.int32),
    net_doping=Nd_2d - Na_2d, total_doping=Nd_2d + Na_2d,
    Nd=Nd_2d, Na=Na_2d,
    contacts={"anode": Contact("anode", "ohmic", left_idx), "cathode": Contact("cathode", "ohmic", right_idx)},
    region_materials={int(RegionType.SILICON): mat_si},
)
sol_s = DeviceSolver2D(mesh_s, config=SolverConfig(mobility_model="constant", enable_srh=True, enable_incomplete_ionization=False))
eq_s = sol_s.solve_equilibrium()

mesh_u0 = make_unstructured_rect_mesh(
    x, y,
    region_materials={int(RegionType.SILICON): mat_si},
    contacts={"anode": ("ohmic", left_idx), "cathode": ("ohmic", right_idx)},
    use_delaunay=False,
)
msh_tmp = UNVAL_DIR / "pn_diode_test.msh"
write_gmsh_msh_v2(mesh_u0, msh_tmp)
mesh_u = load_gmsh_msh(msh_tmp, region_materials={"silicon": mat_si})
mesh_u.Na = np.where(mesh_u.x < 0.5 * L, Na_val, 0.0)
mesh_u.Nd = np.where(mesh_u.x >= 0.5 * L, Nd_val, 0.0)
sol_u = UnstructuredSolver2D(mesh_u, config=UnstructuredSolverConfig(mobility_model="constant", enable_srh=True))
eq_u = sol_u.solve_equilibrium()

rng = np.random.default_rng(42)
pts_j = np.column_stack([X.ravel(), Y.ravel()]).copy()
dx0, dy0 = L / (nx - 1), W / (ny - 1)
is_int = (pts_j[:, 0] > 1e-12) & (pts_j[:, 0] < L - 1e-12) & (pts_j[:, 1] > 1e-12) & (pts_j[:, 1] < W - 1e-12)
is_int &= np.abs(pts_j[:, 0] - 0.5 * L) > 0.6 * dx0
pts_j[is_int, 0] += rng.uniform(-0.15 * dx0, 0.15 * dx0, size=int(np.sum(is_int)))
pts_j[is_int, 1] += rng.uniform(-0.15 * dy0, 0.15 * dy0, size=int(np.sum(is_int)))
S_iso = max(L, W)
tri_j = Delaunay(np.column_stack([pts_j[:, 0] / S_iso, pts_j[:, 1] / S_iso])).simplices.astype(np.int64)
mesh_j = UnstructuredMesh2D(
    points=pts_j, triangles=tri_j,
    tri_region=np.full(tri_j.shape[0], int(RegionType.SILICON), dtype=np.int32),
    region_materials={int(RegionType.SILICON): mat_si},
    contacts={"anode": Contact("anode", "ohmic", left_idx), "cathode": Contact("cathode", "ohmic", right_idx)},
    Na=np.where(pts_j[:, 0] < 0.5 * L, Na_val, 0.0),
    Nd=np.where(pts_j[:, 0] >= 0.5 * L, Nd_val, 0.0),
)
sol_j = UnstructuredSolver2D(mesh_j, config=UnstructuredSolverConfig(mobility_model="constant", enable_srh=True))
eq_j = sol_j.solve_equilibrium()

Vbi_an = mat_si.V_T * np.log(Na_val * Nd_val / (mat_si.ni ** 2))
W_dep_an = np.sqrt(2.0 * mat_si.eps / Q_E * (1.0 / Na_val + 1.0 / Nd_val) * Vbi_an)
rho_s = np.abs(eq_s.p[ny // 2, :] - eq_s.n[ny // 2, :] + (Nd_2d[ny // 2, :] - Na_2d[ny // 2, :]))
dep_mask = rho_s > 0.1 * Nd_val
W_dep_num = float(x[dep_mask][-1] - x[dep_mask][0])

biases_pn = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
J_s, J_u, J_j = [], [], []
for V in biases_pn:
    rs = sol_s.solve_bias({"anode": float(V), "cathode": 0.0})
    ru = sol_u.solve_bias({"anode": float(V), "cathode": 0.0})
    rj = sol_j.solve_bias({"anode": float(V), "cathode": 0.0})
    J_s.append(rs.currents["anode"] / W)
    J_u.append(ru.currents["anode"] / W)
    J_j.append(rj.currents["anode"] / W)
J_s = np.array(J_s)
J_u = np.array(J_u)
J_j = np.array(J_j)

Dn = mat_si.mu_n0 * mat_si.V_T
Dp = mat_si.mu_p0 * mat_si.V_T
Ln_diff = np.sqrt(Dn * mat_si.tau_n)
Lp_diff = np.sqrt(Dp * mat_si.tau_p)
Wp = W_dep_an * Nd_val / (Na_val + Nd_val)
Wn = W_dep_an * Na_val / (Na_val + Nd_val)
L_p_neutral = max(0.5 * L - Wp, 1e-6)
L_n_neutral = max(0.5 * L - Wn, 1e-6)
J0_an = Q_E * (mat_si.ni ** 2) * (
    Dp / (Nd_val * Lp_diff * np.tanh(L_n_neutral / Lp_diff))
    + Dn / (Na_val * Ln_diff * np.tanh(L_p_neutral / Ln_diff))
)
J_shockley = J0_an * (np.exp(biases_pn / mat_si.V_T) - 1.0)

summary["pn_diode"] = {
    "Vbi_analytic_V": float(Vbi_an),
    "Vbi_struct_V": float(np.max(eq_s.psi) - np.min(eq_s.psi)),
    "Vbi_unstruct_V": float(np.max(eq_u.psi) - np.min(eq_u.psi)),
    "Vbi_delaunay_jitter_V": float(np.max(eq_j.psi) - np.min(eq_j.psi)),
    "W_dep_analytic_um": float(W_dep_an * 1e4),
    "W_dep_num_um": float(W_dep_num * 1e4),
    "max_rel_diff_struct_vs_unstruct": float(np.max(np.abs(J_u - J_s) / np.maximum(np.abs(J_s), 1e-30))),
    "max_rel_diff_struct_vs_delaunay_jitter": float(np.max(np.abs(J_j - J_s) / np.maximum(np.abs(J_s), 1e-30))),
    "J_0p6V_struct_A_cm2": float(J_s[-1]),
    "J_0p6V_unstruct_A_cm2": float(J_u[-1]),
    "J_0p6V_delaunay_A_cm2": float(J_j[-1]),
}

# =========================================================================
# 2. MOS Capacitor: Structured vs Unstructured
# =========================================================================
tox = 10.0e-7
tsi = 0.5e-4
Lx_m = 0.2e-4
x_m = np.linspace(0.0, Lx_m, 7)
y_ox = np.linspace(0.0, tox, 5)
y_si = np.linspace(tox, tox + tsi, 45)[1:]
y_m = np.concatenate([y_ox, y_si])
nx_m, ny_m = x_m.size, y_m.size
ymid = 0.5 * (y_m[:-1] + y_m[1:])
creg_m = np.broadcast_to(np.where(ymid[:, None] < tox, int(RegionType.OXIDE), int(RegionType.SILICON)).astype(np.int32), (ny_m - 1, nx_m - 1)).copy()
Xm, Ym = np.meshgrid(x_m, y_m)
Na_m = np.where(Ym >= tox - 1e-12, 1.0e17, 0.0)
Nd_m = np.zeros_like(Na_m)
gate_idx = np.arange(nx_m)
sub_idx = (ny_m - 1) * nx_m + np.arange(nx_m)
mat_ox = sio2_material()

mesh_ms = Mesh2D(
    x=x_m, y=y_m, cell_region=creg_m,
    net_doping=-Na_m, total_doping=Na_m, Nd=Nd_m, Na=Na_m,
    contacts={"gate": Contact("gate", "gate", gate_idx), "substrate": Contact("substrate", "ohmic", sub_idx)},
    region_materials={int(RegionType.SILICON): mat_si, int(RegionType.OXIDE): mat_ox},
)
sol_ms = DeviceSolver2D(mesh_ms, config=SolverConfig(mobility_model="constant", enable_srh=False, enable_incomplete_ionization=False))

mesh_mu = make_unstructured_rect_mesh(
    x_m, y_m,
    region_fn=lambda cx, cy: int(RegionType.OXIDE) if cy < tox else int(RegionType.SILICON),
    region_materials={int(RegionType.SILICON): mat_si, int(RegionType.OXIDE): mat_ox},
    contacts={"gate": ("gate", gate_idx), "substrate": ("ohmic", sub_idx)},
    use_delaunay=False,
)
mesh_mu.Na = np.where(mesh_mu.y >= tox - 1e-12, 1.0e17, 0.0)
sol_mu = UnstructuredSolver2D(mesh_mu, config=UnstructuredSolverConfig(mobility_model="constant", enable_srh=False))

Vgs = np.linspace(-1.5, 1.5, 13)
psi_s_struct, psi_s_unstruct = [], []
if_nodes = np.where(np.abs(mesh_mu.y - tox) < 1e-12)[0]
for Vg in Vgs:
    rms = sol_ms.solve_equilibrium({"gate": float(Vg), "substrate": 0.0})
    rmu = sol_mu.solve_equilibrium({"gate": float(Vg), "substrate": 0.0})
    psi_s_struct.append(float(np.mean(rms.psi[4, :])))
    psi_s_unstruct.append(float(np.mean(rmu.psi[if_nodes])))
psi_s_struct = np.array(psi_s_struct)
psi_s_unstruct = np.array(psi_s_unstruct)

summary["mos_cap"] = {
    "max_abs_diff_psi_s_V": float(np.max(np.abs(psi_s_unstruct - psi_s_struct))),
    "Vg_range_V": [-1.5, 1.5],
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.8))
ax1.semilogy(biases_pn, J_s, "k-", lw=1.6, label="Structured Mesh2D")
ax1.semilogy(biases_pn, J_u, "ro", ms=4.5, mfc="none", label="Gmsh Unstructured")
ax1.semilogy(biases_pn, J_j, "b^", ms=3.8, mfc="none", label="Delaunay (jittered)")
ax1.semilogy(biases_pn, J_shockley, "g--", lw=1.0, label="Analytic Shockley")
ax1.set_xlabel("Anode Bias $V$ (V)")
ax1.set_ylabel("Current Density $J$ (A/cm$^2$)")
ax1.set_title("(a) Si PN Diode I-V")
ax1.legend(fontsize=6.5, loc="lower right")
ax1.grid(True, alpha=0.3)

ax2.plot(Vgs, psi_s_struct, "k-", lw=1.6, label="Structured Mesh2D")
ax2.plot(Vgs, psi_s_unstruct, "ro", ms=4.2, mfc="none", label="Gmsh Unstructured")
ax2.set_xlabel("Gate Voltage $V_g$ (V)")
ax2.set_ylabel("Surface Potential $\\psi_s$ (V)")
ax2.set_title("(b) MOS Capacitor ($t_{ox}=10$ nm)")
ax2.legend(fontsize=6.5, loc="upper left")
ax2.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(FIG_DIR / "devsim_unstructured_validation.png", dpi=300)
plt.close(fig)

# =========================================================================
# 3. Symbolic SRH exact equivalence + 4H-SiC Extended Precision
# =========================================================================
sym_srh = symbolic_srh_model(mat_si.ni, mat_si.tau_n, mat_si.tau_p)
sol_sym = UnstructuredSolver2D(
    mesh_u,
    config=UnstructuredSolverConfig(mobility_model="constant", enable_srh=False, custom_recombination=[sym_srh]),
)
sol_sym.solve_equilibrium()
J_sym = []
for V in biases_pn:
    rsym = sol_sym.solve_bias({"anode": float(V), "cathode": 0.0})
    J_sym.append(rsym.currents["anode"] / W)
J_sym = np.array(J_sym)
sym_max_rel = float(np.max(np.abs(J_sym - J_u) / np.maximum(np.abs(J_u), 1e-30)))
summary["symbolic_srh"] = {
    "max_rel_diff_J": sym_max_rel,
    "J_0p6V_builtin_A_cm2": float(J_u[-1]),
    "J_0p6V_symbolic_A_cm2": float(J_sym[-1]),
}

mat_sic = sic4h_material()
L_sic = 4.0e-4
N_sic = 41
x_sic = np.linspace(0.0, L_sic, N_sic)
Na_sic = np.where(x_sic < 0.5 * L_sic, 1.0e17, 0.0)
Nd_sic = np.where(x_sic >= 0.5 * L_sic, 1.0e16, 0.0)
y_sic = np.linspace(0.0, 1.0e-4, 3)
m_sic = make_unstructured_rect_mesh(
    x_sic, y_sic, region_materials={1: mat_sic},
    contacts={"anode": ("ohmic", np.arange(3) * N_sic), "cathode": ("ohmic", np.arange(3) * N_sic + (N_sic - 1))},
    use_delaunay=False,
)
m_sic.Na = np.where(m_sic.x < 0.5 * L_sic, 1.0e17, 0.0)
m_sic.Nd = np.where(m_sic.x >= 0.5 * L_sic, 1.0e16, 0.0)
sol_f64 = UnstructuredSolver2D(m_sic, config=UnstructuredSolverConfig(mobility_model="constant", enable_srh=True))
sol_f64.solve_equilibrium()
sol_q = ExtendedPrecisionDiode1D(x_sic, Nd_sic, Na_sic, material=mat_sic, dps=34, enable_srh=True)
sol_q.solve_equilibrium()

V_rev = np.array([-0.5, -1.0, -2.0, -3.0, -5.0])
J_f64_rev, J_q_rev = [], []
for V in V_rev:
    rf = sol_f64.solve_bias({"anode": float(V), "cathode": 0.0})
    rq = sol_q.solve_bias(float(V))
    J_f64_rev.append(rf.currents["anode"] / 1.0e-4)
    J_q_rev.append(rq.current_A_cm2)
J_f64_rev = np.array(J_f64_rev)
J_q_rev = np.array(J_q_rev)

Vbi_sic = mat_sic.V_T * np.log(1e17 * 1e16 / (mat_sic.ni ** 2))
W_rev_arr = np.sqrt(2.0 * mat_sic.eps / Q_E * (1.0 / 1e17 + 1.0 / 1e16) * (Vbi_sic - V_rev))
J_gen_upper = Q_E * mat_sic.ni * W_rev_arr / (2.0 * mat_sic.tau_n)

summary["extended_precision_sic"] = {
    "V_rev_V": V_rev.tolist(),
    "J_float64_A_cm2": J_f64_rev.tolist(),
    "J_quad34_A_cm2": J_q_rev.tolist(),
    "J_analytic_upper_A_cm2": J_gen_upper.tolist(),
    "noise_floor_reduction_decades_at_m1V": float(np.log10(abs(J_f64_rev[1]) / max(abs(J_q_rev[1]), 1e-300))),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.8))
ax1.semilogy(-V_rev, np.abs(J_f64_rev), "rs--", ms=4.5, label="float64 (noise floor, wrong sign)")
ax1.semilogy(-V_rev, np.abs(J_q_rev), "bo-", ms=4.5, label="Quad precision (dps=34, $J<0$)")
ax1.semilogy(-V_rev, J_gen_upper, "k:", lw=1.2, label="Analytic SRH upper bound")
ax1.set_xlabel("Reverse Bias $|V|$ (V)")
ax1.set_ylabel("Leakage $|J|$ (A/cm$^2$)")
ax1.set_title("(a) 4H-SiC Off-State Leakage")
ax1.legend(fontsize=6.0, loc="center right")
ax1.grid(True, alpha=0.3)

ax2.semilogy(biases_pn, J_u, "k-", lw=1.6, label="Built-in SRH")
ax2.semilogy(biases_pn, J_sym, "ro", ms=4.5, mfc="none", label="SymPy SymbolicNodeModel")
ax2.set_xlabel("Anode Bias $V$ (V)")
ax2.set_ylabel("Current Density $J$ (A/cm$^2$)")
ax2.set_title(f"(b) Symbolic SRH (max diff {sym_max_rel:.1e})")
ax2.legend(fontsize=6.5, loc="lower right")
ax2.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(FIG_DIR / "devsim_precision_and_symbolic.png", dpi=300)
plt.close(fig)

# =========================================================================
# 4. Optional DEVSIM Cross-Check (results/unvalidated)
# =========================================================================
if is_devsim_available():
    xc = run_devsim_pn_diode_1d(
        L, Na_val, Nd_val, biases_pn,
        n_points=81, mu_n=mat_si.mu_n0, mu_p=mat_si.mu_p0,
        ni=mat_si.ni, tau_n=mat_si.tau_n, tau_p=mat_si.tau_p,
        eps_r=mat_si.eps_rel, T=mat_si.T,
    )
    rel_xc = np.abs(J_u - xc.currents_A_cm2) / np.maximum(np.abs(xc.currents_A_cm2), 1e-30)
    summary["devsim_crosscheck"] = {
        "available": True,
        "Vbi_DEVSIM_V": float(xc.Vbi_V),
        "Vbi_SimTCAD_V": float(np.max(eq_u.psi) - np.min(eq_u.psi)),
        "biases_V": biases_pn.tolist(),
        "J_SimTCAD_A_cm2": J_u.tolist(),
        "J_DEVSIM_A_cm2": xc.currents_A_cm2.tolist(),
        "rel_diff_pct": (rel_xc * 100.0).tolist(),
    }
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    ax.semilogy(biases_pn, J_u, "k-", lw=1.6, label="SimTCAD (Unstructured)")
    ax.semilogy(biases_pn, xc.currents_A_cm2, "ro", ms=4.5, mfc="none", label="DEVSIM (Cross-check)")
    ax.set_xlabel("Anode Bias $V$ (V)")
    ax.set_ylabel("Current Density $J$ (A/cm$^2$)")
    ax.set_title("Solver Cross-Check: SimTCAD vs DEVSIM")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(UNVAL_DIR / "devsim_diode_crosscheck.png", dpi=300)
    plt.close(fig)

# =========================================================================
# 5. Unvalidated GaN Field-Plate Unstructured Mesh-Convergence Study
# =========================================================================
mat_gan = gan_material()
mat_sin = sin_material()
fp_study = []
for n_ref in (25, 41, 61):
    Lx_g = 6.0e-4
    t_sin = 0.2e-4
    t_gan = 2.0e-4
    x_g = np.unique(np.concatenate([
        np.linspace(0.0, 1.0e-4, max(5, n_ref // 4)),
        np.linspace(1.0e-4, 2.5e-4, n_ref // 2),
        np.linspace(2.5e-4, Lx_g, n_ref // 2),
    ]))
    y_g = np.unique(np.concatenate([
        np.linspace(0.0, t_sin, 5),
        np.linspace(t_sin, t_sin + t_gan, max(12, n_ref // 2)),
    ]))
    Xg, Yg = np.meshgrid(x_g, y_g)
    pts_g = np.column_stack([Xg.ravel(), Yg.ravel()])
    gate_fp_idx = np.where(
        ((np.abs(pts_g[:, 1] - t_sin) < 1e-12) & (pts_g[:, 0] <= 1.0e-4 + 1e-12))
        | ((np.abs(pts_g[:, 1]) < 1e-12) & (pts_g[:, 0] <= 2.5e-4 + 1e-12))
    )[0]
    drain_idx = np.where((np.abs(pts_g[:, 0] - Lx_g) < 1e-12) & (pts_g[:, 1] >= t_sin - 1e-12))[0]

    m_fp = make_unstructured_rect_mesh(
        x_g, y_g,
        region_fn=lambda cx, cy: int(RegionType.SIN) if cy < t_sin else int(RegionType.GAN),
        region_materials={int(RegionType.GAN): mat_gan, int(RegionType.SIN): mat_sin},
        contacts={"gate_fp": ("gate", gate_fp_idx), "drain": ("gate", drain_idx)},
        use_delaunay=True,
    )
    eu, ev = m_fp.edge_u, m_fp.edge_v
    pc = m_fp.edge_eps_w / np.maximum(m_fp.edge_d, 1e-30)
    rows = np.concatenate([eu, ev, eu, ev])
    cols = np.concatenate([eu, ev, ev, eu])
    vals = np.concatenate([pc, pc, -pc, -pc])
    Lmat = sparse.coo_matrix((vals, (rows, cols)), shape=(m_fp.n_nodes, m_fp.n_nodes)).tolil()
    rhs = np.zeros(m_fp.n_nodes)
    for idx in gate_fp_idx:
        Lmat.rows[idx] = [int(idx)]
        Lmat.data[idx] = [1.0]
        rhs[idx] = 0.0
    for idx in drain_idx:
        Lmat.rows[idx] = [int(idx)]
        Lmat.data[idx] = [1.0]
        rhs[idx] = 300.0
    psi_fp = spsolve(Lmat.tocsr(), rhs)
    gan_e = m_fp.edge_semi_w > 0.0
    E_gan = np.abs(psi_fp[ev[gan_e]] - psi_fp[eu[gan_e]]) / m_fp.edge_d[gan_e]
    E_peak_MVcm = float(np.max(E_gan)) * 1e-6
    fp_study.append({"n_ref": n_ref, "n_nodes": m_fp.n_nodes, "n_tris": m_fp.n_triangles, "E_peak_MV_cm": E_peak_MVcm})

summary["gan_fp_unvalidated_mesh_study"] = {
    "note": "Unvalidated electrostatic mesh-convergence check at Vd=300V; not matched to Micromachines 2022 (missing gate recess depth & Si substrate).",
    "runs": fp_study,
}

fig, ax = plt.subplots(figsize=(3.8, 2.6))
ax.plot([r["n_tris"] for r in fp_study], [r["E_peak_MV_cm"] for r in fp_study], "bo-", ms=5)
ax.set_xlabel("Number of Triangles")
ax.set_ylabel("Peak GaN $|E|$ at $V_d=300$ V (MV/cm)")
ax.set_title("Unvalidated: GaN FP Unstructured Mesh Study")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(UNVAL_DIR / "gan_fp_mesh_convergence.png", dpi=300)
plt.close(fig)

(UNVAL_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
(UNVAL_DIR / "README.md").write_text(
    "# Unvalidated DEVSIM-Port Outputs\n\n"
    "- devsim_diode_crosscheck.png: Solver-to-solver cross-check against DEVSIM (not literature validation).\n"
    "- gan_fp_mesh_convergence.png: Electrostatic GaN field-plate peak-field mesh study at Vd=300 V. "
    "Kept unvalidated because the Micromachines 2022 device lacks published gate-recess depth and Si substrate modeling.\n",
    encoding="utf-8",
)
print(json.dumps(summary, indent=2))
