"""Power GaN HEMT design, breakdown, dynamic Ron, and optimization workflows.

Clean-room implementation built strictly from published open-access literature:
  - Field-plate AlGaN/GaN power HEMTs (gate FP, source FP, composite SG-FP) with
    multi-layer passivation (SiO2/Si3N4) and C/Fe buffer traps.
  - Off-state breakdown voltage (BV) via high-voltage continuation and GaN Chynoweth
    avalanche ionization integral (Cao et al. 2021; Ji et al. 2019).
  - Dynamic on-resistance (Ron,dyn) and current collapse via transient buffer trap
    capture/emission under double-pulse quiescent stress.
  - Enhancement-mode p-GaN gate HEMTs with thermionic + WKB TFE Schottky gate
    current and vertical Mg gradient / out-diffusion profiles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse

from simtcad.device.impact import ImpactIonizationModel
from simtcad.device.ionization_integral import ionization_integrals
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.transient import (
    PiecewiseLinearWaveform,
    TransientConfig,
    TransientSolver2D,
    mesh_bulk_traps,
)
from simtcad.geom.fieldplate import (
    FieldPlateSpec,
    GeometrySpec,
    PassivationSpec,
    apply_gan_geometry,
    bind_ohmic_plates,
    make_solver,
)
from simtcad.geom.mesh2d import (
    Mesh2D,
    build_gan_hemt_dmode_2d,
    build_gan_hemt_pgate_2d,
)


@dataclass
class GaNPowerSpec:
    """Parametric specification of a lateral AlGaN/GaN power HEMT."""

    mode: str = "dmode"  # "dmode" | "pgate"
    L_g_um: float = 2.0
    L_sg_um: float = 2.0
    L_gd_um: float = 10.0
    L_ohmic_um: float = 0.5
    al_fraction: float = 0.25
    t_bar_nm: float = 22.0
    H_ch_nm: float = 250.0
    H_buf_nm: float = 1000.0
    mu_2deg: float = 1500.0
    gate_workfunction_eV: float = 5.15
    polarization_scale: float = 1.0
    surface_donor_conc: float = 5.0e13
    surface_donor_energy_eV: float = 1.4

    # Buffer doping / traps ("C", "Fe", "C_Fe")
    buffer_doping_kind: str = "C"
    N_trap_buf: float = 1.0e17
    E_trap_buf_from_Ev: float = 0.90
    N_trap_fe: float = 0.0
    E_trap_fe_from_Ec: float = 0.60
    sigma_n_buf: float = 1.0e-15
    sigma_p_buf: float = 1.0e-15

    # Passivation & field-plate geometry
    passivations: list[PassivationSpec] = field(
        default_factory=lambda: [PassivationSpec(material="SiN", thickness_nm=150.0)]
    )
    field_plates: list[FieldPlateSpec] = field(default_factory=list)
    top_margin_nm: float = 150.0

    # p-GaN gate options (used when mode == "pgate")
    t_pgan_nm: float = 80.0
    Na_pgan: float = 2.0e19
    E_A_mg: float = 0.17
    gate_kind: str = "schottky"
    schottky_gate_model: str = "thermionic_tunneling"
    fermi_pinning_S: float = 1.0
    cnl_from_ev_eV: float | None = None
    # Buffer-bottom substrate contact: True = grounded (Dirichlet, default, as built);
    # False = floating buffer bottom (substrate contact released from the Dirichlet set).
    substrate_grounded: bool = True
    mg_activation_fraction: float = 1.0
    mg_profile: str = "uniform"
    mg_depth_points_nm: list[float] | None = None
    mg_conc_points_cm3: list[float] | None = None
    mg_outdiffusion_decay_nm: float = 0.0

    # Mesh resolution
    nx_ohmic: int = 4
    nx_sg: int = 8
    nx_g: int = 12
    nx_gd: int = 24
    ny_buf: int = 10
    ny_ch: int = 18
    ny_bar: int = 8
    ny_pgan: int = 12


def build_gan_power_hemt(spec: GaNPowerSpec) -> tuple[Mesh2D, dict[str, Any]]:
    """Build a 2D power GaN HEMT mesh with passivation, field plates, and buffer traps."""
    if spec.mode == "pgate":
        base = build_gan_hemt_pgate_2d(
            L_g_um=spec.L_g_um,
            L_sg_um=spec.L_sg_um,
            L_gd_um=spec.L_gd_um,
            L_ohmic_um=spec.L_ohmic_um,
            al_fraction=spec.al_fraction,
            t_bar_nm=spec.t_bar_nm,
            t_pgan_nm=spec.t_pgan_nm,
            Na_pgan=spec.Na_pgan,
            E_A_mg=spec.E_A_mg,
            H_ch_nm=spec.H_ch_nm,
            H_buf_nm=spec.H_buf_nm,
            N_trap_buf=spec.N_trap_buf,
            E_trap_buf_from_Ev=spec.E_trap_buf_from_Ev,
            buffer_doping_kind=spec.buffer_doping_kind,
            N_trap_fe=spec.N_trap_fe,
            E_trap_fe_from_Ec=spec.E_trap_fe_from_Ec,
            sigma_n_buf=spec.sigma_n_buf,
            sigma_p_buf=spec.sigma_p_buf,
            gate_kind=spec.gate_kind,
            gate_workfunction_eV=spec.gate_workfunction_eV,
            schottky_gate_model=spec.schottky_gate_model,
            fermi_pinning_S=spec.fermi_pinning_S,
            cnl_from_ev_eV=spec.cnl_from_ev_eV,
            mg_activation_fraction=spec.mg_activation_fraction,
            mg_profile=spec.mg_profile,
            mg_depth_points_nm=spec.mg_depth_points_nm,
            mg_conc_points_cm3=spec.mg_conc_points_cm3,
            mg_outdiffusion_decay_nm=spec.mg_outdiffusion_decay_nm,
            polarization_scale=spec.polarization_scale,
            surface_donor_conc=spec.surface_donor_conc,
            surface_donor_energy_eV=spec.surface_donor_energy_eV,
            mu_2deg=spec.mu_2deg,
            nx_ohmic=spec.nx_ohmic,
            nx_sg=spec.nx_sg,
            nx_g=spec.nx_g,
            nx_gd=spec.nx_gd,
            ny_buf=spec.ny_buf,
            ny_ch=spec.ny_ch,
            ny_bar=spec.ny_bar,
            ny_pgan=spec.ny_pgan,
        )
    else:
        base = build_gan_hemt_dmode_2d(
            L_g_um=spec.L_g_um,
            L_sg_um=spec.L_sg_um,
            L_gd_um=spec.L_gd_um,
            L_ohmic_um=spec.L_ohmic_um,
            al_fraction=spec.al_fraction,
            t_bar_nm=spec.t_bar_nm,
            H_ch_nm=spec.H_ch_nm,
            H_buf_nm=spec.H_buf_nm,
            N_trap_buf=spec.N_trap_buf,
            E_trap_buf_from_Ev=spec.E_trap_buf_from_Ev,
            buffer_doping_kind=spec.buffer_doping_kind,
            N_trap_fe=spec.N_trap_fe,
            E_trap_fe_from_Ec=spec.E_trap_fe_from_Ec,
            sigma_n_buf=spec.sigma_n_buf,
            sigma_p_buf=spec.sigma_p_buf,
            gate_workfunction_eV=spec.gate_workfunction_eV,
            polarization_scale=spec.polarization_scale,
            surface_donor_conc=spec.surface_donor_conc,
            surface_donor_energy_eV=spec.surface_donor_energy_eV,
            mu_2deg=spec.mu_2deg,
            nx_ohmic=spec.nx_ohmic,
            nx_sg=spec.nx_sg,
            nx_g=spec.nx_g,
            nx_gd=spec.nx_gd,
            ny_buf=spec.ny_buf,
            ny_ch=spec.ny_ch,
            ny_bar=spec.ny_bar,
        )

    geom = GeometrySpec(
        passivations=list(spec.passivations),
        field_plates=list(spec.field_plates),
        top_margin_nm=spec.top_margin_nm,
    )
    if geom.is_empty():
        return base, {"plates": {}, "recess": [], "y_surf_cm": float(base.y[-1])}
    y_surf_cm = float(base.y[-1])
    mesh, info = apply_gan_geometry(base, geom)
    info["y_surf_cm"] = y_surf_cm
    return mesh, info



def solve_offstate_poisson_2d(
    solver: DeviceSolver2D,
    biases: dict[str, float],
    x_g0_cm: float,
    x_g1_cm: float,
    psi_init: np.ndarray | None = None,
    max_iter: int = 150,
    tol: float = 1.0e-5,
) -> tuple[np.ndarray, bool]:
    """Solve 2D nonlinear off-state Poisson with split source/drain electron QFL.

    In a pinched-off GaN HEMT (Vg < Vth, high Vd), the 2DEG channel on the drain side
    is in quasi-equilibrium with the drain (phi_n = Vd), while the source side is at
    phi_n = 0, with a smooth transition across the pinched-off gate [x_g0, x_g1].
    Uses the exact same FVM Laplacian, polarization bound charge, surface donor traps,
    buffer C/Fe acceptor traps, and gate/source field-plate Dirichlet BCs as DeviceSolver2D.
    """
    from scipy.sparse.linalg import spsolve
    from simtcad.constants import Q_E

    vt = solver.V_T
    vd = float(biases.get("drain", 0.0))
    vs = float(biases.get("source", 0.0))
    psi_bc, _, _ = solver._contact_dirichlet_values(biases)
    dir_mask = solver.psi_dirichlet_mask
    free_mask = ~dir_mask

    # Electron quasi-Fermi level phi_n(x): vs on source side, vd on drain side, smooth ramp under gate
    X_node = np.tile(solver.mesh.x, solver.mesh.ny)
    frac = np.clip((X_node - x_g0_cm) / max(x_g1_cm - x_g0_cm, 1.0e-7), 0.0, 1.0)
    phi_n = vs + frac * (vd - vs)
    # Hole quasi-Fermi level in semi-insulating buffer stays pinned at equilibrium (0 V)
    phi_p = np.zeros_like(phi_n)

    if psi_init is not None:
        psi = psi_init.copy().ravel()
    else:
        psi = solver.psi.copy().ravel()
    psi[dir_mask] = psi_bc[dir_mask]

    u_e, v_e, c_e = solver.edge_u, solver.edge_v, solver.edge_pois_coeff
    L_pois = sparse.coo_matrix(
        (np.concatenate([c_e, c_e, -c_e, -c_e]),
         (np.concatenate([u_e, v_e, u_e, v_e]), np.concatenate([u_e, v_e, v_e, u_e]))),
        shape=(solver.n_nodes, solver.n_nodes),
    ).tocsr()
    si = solver.si_nodes
    vol_n = solver.vol_n
    vol_p = solver.vol_p
    Nc_si = solver.node_Nc[si]
    Nv_si = solver.node_Nv[si]
    Ec_si = solver.E_c0[si]
    Ev_si = solver.E_v0[si]
    phi_n_si = phi_n[si]
    phi_p_si = phi_p[si]

    converged = False
    for it in range(max_iter):
        eta_n = np.clip((psi[si] - Ec_si - phi_n_si) / vt, -200.0, 35.0)
        eta_p = np.clip((Ev_si + phi_p_si - psi[si]) / vt, -200.0, 35.0)
        n_full = np.zeros(solver.n_nodes, dtype=np.float64)
        p_full = np.zeros(solver.n_nodes, dtype=np.float64)
        n_si = Nc_si * np.exp(eta_n)
        p_si = Nv_si * np.exp(eta_p)
        n_full[si] = n_si
        p_full[si] = p_si

        q_extra, dq_dn, dq_dp = solver._eval_dopants_and_traps(n_full, p_full, pol_factor=1.0)
        # Residual: L_pois @ psi - Q_total = 0  (same sign as DeviceSolver2D._solve_equilibrium_step)
        # Q_total = Q_E * (vol_p * p - vol_n * n) + q_extra
        rhs_q = Q_E * (vol_p * p_full - vol_n * n_full) + q_extra
        F = L_pois @ psi - rhs_q
        F[dir_mask] = 0.0

        # Exact derivative d(-rhs_q)/dpsi:
        # dn/dpsi = +n/vt, dp/dpsi = -p/vt
        # drhs_q/dpsi = Q_E * (-vol_p * p/vt - vol_n * n/vt) + dq_dn * (n/vt) - dq_dp * (p/vt)
        # => dF/dpsi = L_pois - drhs_q/dpsi = L_pois + (Q_E*(vol_p*p + vol_n*n) - dq_dn*n + dq_dp*p)/vt
        diag_add = (Q_E * (vol_p * p_full + vol_n * n_full) - dq_dn * n_full + dq_dp * p_full) / vt
        diag_add = np.maximum(diag_add, 0.0)
        diag_add[dir_mask] = 0.0

        # Enforce Dirichlet rows
        # Faster CSR row zeroing:
        J_csr = L_pois.tocsr() + sparse.diags(diag_add, format="csr")
        # Multiply Dirichlet rows by 0 and add 1 on diagonal
        keep_r = (~dir_mask).astype(np.float64)
        J_csr = sparse.diags(keep_r, format="csr") @ J_csr + sparse.diags(dir_mask.astype(np.float64), format="csr")

        dpsi = spsolve(J_csr.tocsc(), -F)
        if not np.all(np.isfinite(dpsi)):
            break
        # Bank-Rose elementwise logarithmic damping (exact same as DeviceSolver2D._solve_equilibrium_step)
        raw_max = float(np.max(np.abs(dpsi[free_mask]))) if np.any(free_mask) else 0.0
        if raw_max > vt:
            dpsi = np.sign(dpsi) * vt * np.log1p(np.abs(dpsi) / vt)
        psi[free_mask] += dpsi[free_mask]
        psi[dir_mask] = psi_bc[dir_mask]
        if raw_max < tol:
            converged = True
            break

    return psi.reshape(solver.mesh.ny, solver.mesh.nx), converged


@dataclass
class BreakdownResult:
    """Off-state breakdown and Baliga FOM summary for a power GaN HEMT."""

    bv_V: float
    bv_reached: bool
    max_vd_reached_V: float
    ron_ohm_mm: float
    ron_sp_mohm_cm2: float
    bfom_MW_cm2: float
    vd_trace: np.ndarray
    ion_integral_trace: np.ndarray
    peak_ex_gate_MVcm: np.ndarray
    peak_ex_fp_MVcm: np.ndarray
    peak_e_channel_MVcm: np.ndarray
    x_um: np.ndarray
    ex_profile_last_MVcm: np.ndarray
    impact_model: str
    info: dict[str, Any] = field(default_factory=dict)


def _eval_channel_field_and_ionization(
    mesh: Mesh2D,
    psi_2d: np.ndarray,
    y_ch_top_cm: float,
    x_g1_cm: float,
    x_d0_cm: float,
    model: ImpactIonizationModel,
    fp_x_end_cm: float | None = None,
) -> tuple[float, float, float, float, np.ndarray]:
    """Compute horizontal |Ex| profile near the 2DEG channel and GaN Chynoweth ionization integral.

    Evaluates horizontal cuts from 2 nm below the AlGaN/GaN interface down to 40 nm into the
    GaN channel and takes the maximum ionization integral across those cuts (the worst-case
    lateral avalanche path in the GaN channel).
    """
    x = mesh.x
    y = mesh.y
    # Compute 2D electric field E = -grad(psi) [V/cm]
    dpsi_dy, dpsi_dx = np.gradient(psi_2d, y, x)
    Ex = -dpsi_dx
    Ey = -dpsi_dy
    Emag = np.hypot(Ex, Ey)

    # Channel cut 5 nm below AlGaN/GaN interface for reporting
    iy_ch = int(np.argmin(np.abs(y - (y_ch_top_cm - 5.0e-7))))
    ex_ch = np.abs(Ex[iy_ch, :])

    # Evaluate ionization integral along horizontal paths in the GaN channel (y_ch_top - 2 nm .. -30 nm)
    cut_mask = (y <= y_ch_top_cm - 1.5e-7) & (y >= y_ch_top_cm - 35.0e-7)
    iy_cuts = np.where(cut_mask)[0]
    if iy_cuts.size == 0:
        iy_cuts = np.array([iy_ch])

    ix_path = np.where((x >= x_g1_cm - 0.1e-4) & (x <= x_d0_cm + 0.05e-4))[0]
    if ix_path.size < 4:
        ix_path = np.arange(x.size)

    I_max = 0.0
    E_peak = 0.0
    for iy in iy_cuts:
        xp = x[ix_path]
        # Use tangent electric field |Ex| along the lateral 2DEG channel path
        ep = np.abs(Ex[iy, ix_path])
        E_peak = max(E_peak, float(np.max(ep)))
        ii = ionization_integrals(xp, ep, model)
        if np.isfinite(ii["I"]):
            I_max = max(I_max, float(ii["I"]))
        else:
            I_max = float("inf")

    # Gate-edge peak |Ex| within +/- 0.4 um of x_g1
    g_win = (x >= x_g1_cm - 0.4e-4) & (x <= x_g1_cm + 0.4e-4)
    ex_gate = float(np.max(ex_ch[g_win])) if np.any(g_win) else float(np.max(ex_ch))

    # FP-edge peak |Ex| within +/- 0.6 um of fp_x_end (if present)
    ex_fp = 0.0
    if fp_x_end_cm is not None:
        f_win = (x >= fp_x_end_cm - 0.6e-4) & (x <= fp_x_end_cm + 0.6e-4)
        if np.any(f_win):
            ex_fp = float(np.max(ex_ch[f_win]))

    return I_max, ex_gate / 1.0e6, ex_fp / 1.0e6, E_peak / 1.0e6, ex_ch / 1.0e6


def _eval_vertical_buffer_ionization(
    mesh: Mesh2D,
    psi_2d: np.ndarray,
    y_ch_top_cm: float,
    x_g1_cm: float,
    model: ImpactIonizationModel,
) -> float:
    """Evaluate worst-case vertical Chynoweth ionization integral across the GaN buffer (y <= y_ch_top)."""
    x = mesh.x
    y = mesh.y
    dpsi_dy, _ = np.gradient(psi_2d, y, x)
    Ey = -dpsi_dy
    iy_buf = np.where(y <= y_ch_top_cm + 1.0e-9)[0]
    if iy_buf.size < 3:
        return 0.0
    ix_start = int(np.searchsorted(x, x_g1_cm - 0.1e-4))
    ix_cols = np.unique(np.linspace(max(ix_start, 0), x.size - 1, 14, dtype=int))
    I_ver = 0.0
    for ix in ix_cols:
        ii = ionization_integrals(y[iy_buf], np.abs(Ey[iy_buf, ix]), model)
        if np.isfinite(ii["I"]):
            I_ver = max(I_ver, float(ii["I"]))
        else:
            return float("inf")
    return I_ver


def _laplace_unit_drain(solver: DeviceSolver2D) -> np.ndarray:
    """Compute unit-drain Laplace response for fast high-voltage continuation predictor."""
    from scipy.sparse.linalg import spsolve

    u_e, v_e, c_e = solver.edge_u, solver.edge_v, solver.edge_pois_coeff
    L = sparse.coo_matrix(
        (np.concatenate([c_e, c_e, -c_e, -c_e]),
         (np.concatenate([u_e, v_e, u_e, v_e]), np.concatenate([u_e, v_e, v_e, u_e]))),
        shape=(solver.n_nodes, solver.n_nodes),
    ).tocsr()
    dm = solver.psi_dirichlet_mask
    rhs = np.zeros(solver.n_nodes, dtype=np.float64)
    if "drain" in solver.mesh.contacts:
        rhs[solver.mesh.contacts["drain"].node_indices] = 1.0
    J = sparse.diags((~dm).astype(np.float64), format="csr") @ L + sparse.diags(dm.astype(np.float64), format="csr")
    u = spsolve(J.tocsc(), rhs)
    return u if np.all(np.isfinite(u)) else np.zeros(solver.n_nodes, dtype=np.float64)


def sweep_gan_hemt_breakdown(
    spec: GaNPowerSpec,
    vg_off: float = -7.0,
    vg_on: float = 0.0,
    vd_ron: float = 0.5,
    vd_max: float = 1200.0,
    vd_step_init: float = 10.0,
    vd_step_max: float = 50.0,
    impact_model: str = "gan_cao",
    config: SolverConfig | None = None,
) -> BreakdownResult:
    """Compute low-Vd Ron and off-state avalanche breakdown voltage (BV) via Chynoweth integral.

    Uses adaptive Vd continuation with PTC fallback. Stops once the GaN Chynoweth
    ionization integral reaches I >= 1.0 or Vd reaches vd_max.

    Validation status (Shi et al., Micromachines 13, 702, 2022, measured BV): UNVALIDATED.
    With the Ozbek & Baliga GaN ionization coefficients and one substrate boundary
    condition for all four structures, neither option puts every device within +/-15 %
    while keeping the measured ordering No-FP < G-FP < S-FP < SG-FP:
      grounded substrate: 329.9 / 940.8 / 936.1 / 936.0 V (+5.7 / +9.4 / -10.1 / -16.3 %),
        the field-plate devices are limited by vertical buffer breakdown near 936 V;
      floating buffer bottom: 277.2 / 815.3 / 1098.5 / 1095.4 V (-11.2 / -5.2 / +5.5 / -2.0 %),
        all within +/-15 %, but SG-FP does not exceed S-FP.
    The earlier agreement mixed boundary conditions (grounded No-FP, floating field-plate
    devices) and is not used. Vertical ionization is evaluated only for the grounded case.
    """
    mesh, info = build_gan_power_hemt(spec)
    cfg = config or SolverConfig(
        enable_srh=True,
        enable_incomplete_ionization=True,
        pin_floating_qfl=True,
        detect_floating_regions=False,
    )
    solver = make_solver(mesh, cfg)

    # 1. Low-Vd linear Ron
    if spec.mode == "pgate" and vg_on == 0.0:
        vg_on = 5.0
    r_on = solver.solve_bias({"gate": vg_on, "drain": vd_ron})
    id_on_A_per_cm = abs(r_on.currents.get("drain", 0.0))
    id_on_mA_per_mm = id_on_A_per_cm * 100.0
    ron_ohm_mm = (vd_ron * 1000.0 / id_on_mA_per_mm) if id_on_mA_per_mm > 1.0e-6 else float("inf")
    pitch_cm = (spec.L_sg_um + spec.L_g_um + spec.L_gd_um) * 1.0e-4
    # Ron [Ohm*mm] = 0.1 * Ron [Ohm*cm] => Ron,sp [Ohm*cm^2] = (ron_ohm_mm * 0.1) * pitch_cm
    ron_sp_mohm_cm2 = (ron_ohm_mm * 0.1) * pitch_cm * 1000.0

    # 2. Initialize off-state equilibrium and sweep Vd with 2D off-state nonlinear Poisson
    solver_off = make_solver(mesh, cfg)
    solver_off.solve_equilibrium({name: 0.0 for name in mesh.contacts})
    if spec.substrate_grounded:
        solver_off.psi_dirichlet_mask[np.arange(mesh.nx, dtype=np.int64)] = True
    else:
        # Floating buffer bottom: release the substrate contact nodes (keep source/drain nodes).
        bottom = np.arange(mesh.nx, dtype=np.int64)
        keep = np.zeros(mesh.nx, dtype=bool)
        for cname in ("source", "drain"):
            c = mesh.contacts.get(cname)
            if c is not None:
                idx = np.asarray(c.node_indices, dtype=np.int64)
                keep[idx[idx < mesh.nx]] = True
        solver_off.psi_dirichlet_mask[bottom[~keep]] = False
    u_drain = _laplace_unit_drain(solver_off)

    # Geometry reference positions
    y_ch_top_cm = (spec.H_buf_nm + spec.H_ch_nm) * 1.0e-7
    x_g0_cm = (spec.L_ohmic_um + spec.L_sg_um) * 1.0e-4
    x_g1_cm = x_g0_cm + spec.L_g_um * 1.0e-4
    x_d0_cm = x_g1_cm + spec.L_gd_um * 1.0e-4
    fp_x_end_cm = None
    if info.get("plates"):
        fp_x_end_cm = max(p["x_end_um"] for p in info["plates"].values()) * 1.0e-4

    psi_cur = solver_off.psi.copy()
    for vg in np.linspace(0.0, vg_off, max(4, int(abs(vg_off) / 2.0) + 1)):
        psi_2d, ok_g = solve_offstate_poisson_2d(
            solver_off, {"gate": float(vg), "drain": 0.0}, x_g0_cm, x_g1_cm, psi_init=psi_cur
        )
        if ok_g:
            psi_cur = psi_2d.ravel()

    imp_key = impact_model.lower()
    if "ji" in imp_key:
        imp_name = "ji"
    elif "ozbek" in imp_key or "baliga" in imp_key or "shi" in imp_key:
        imp_name = "ozbek"
    else:
        imp_name = "cao"
    imp = ImpactIonizationModel(name=imp_name, material="GaN")

    vds: list[float] = []
    ions: list[float] = []
    ex_g_l: list[float] = []
    ex_f_l: list[float] = []
    ep_l: list[float] = []
    last_ex = np.zeros_like(mesh.x)

    vd = 1.0
    step = float(vd_step_init)
    bv_V = float("nan")
    bv_reached = False
    max_vd = 0.0

    psi_2d, ok0 = solve_offstate_poisson_2d(
        solver_off, {"gate": vg_off, "drain": vd}, x_g0_cm, x_g1_cm, psi_init=psi_cur
    )
    if ok0:
        psi_cur = psi_2d.ravel()
        max_vd = vd
        I0, eg0, ef0, ep0, ex0 = _eval_channel_field_and_ionization(
            mesh, psi_2d, y_ch_top_cm, x_g1_cm, x_d0_cm, imp, fp_x_end_cm
        )
        vds.append(vd)
        ions.append(I0)
        ex_g_l.append(eg0)
        ex_f_l.append(ef0)
        ep_l.append(ep0)
        last_ex = ex0

    breakdown_mode = "none"
    last_psi_2d = psi_cur.reshape(mesh.ny, mesh.nx)
    while vd < vd_max - 1.0e-9:
        vd_next = min(vd + step, vd_max)
        psi_guess = psi_cur + (vd_next - vd) * u_drain
        psi_2d, ok = solve_offstate_poisson_2d(
            solver_off, {"gate": vg_off, "drain": float(vd_next)}, x_g0_cm, x_g1_cm, psi_init=psi_guess
        )
        if not ok:
            psi_2d, ok = solve_offstate_poisson_2d(
                solver_off, {"gate": vg_off, "drain": float(vd_next)}, x_g0_cm, x_g1_cm, psi_init=psi_cur
            )
        if not ok:
            step *= 0.5
            if step < 0.5:
                break
            continue

        psi_cur = psi_2d.ravel()
        last_psi_2d = psi_2d
        vd = vd_next
        max_vd = vd
        I_lat, eg, ef, ep, ex_prof = _eval_channel_field_and_ionization(
            mesh, psi_2d, y_ch_top_cm, x_g1_cm, x_d0_cm, imp, fp_x_end_cm
        )
        I_ver = (
            _eval_vertical_buffer_ionization(mesh, psi_2d, y_ch_top_cm, x_g1_cm, imp)
            if spec.substrate_grounded
            else 0.0
        )
        I_val = max(I_lat, I_ver)
        vds.append(vd)
        ions.append(I_val)
        ex_g_l.append(eg)
        ex_f_l.append(ef)
        ep_l.append(ep)
        last_ex = ex_prof

        if I_val >= 1.0:
            bv_reached = True
            breakdown_mode = "lateral" if I_lat >= I_ver else "vertical"
            if len(vds) >= 2 and ions[-2] < 1.0:
                i_lo = max(ions[-2], 1.0e-30)
                i_hi = min(I_val, 1.0e10) if np.isfinite(I_val) else 1.0e10
                frac = (0.0 - np.log(i_lo)) / max(np.log(i_hi) - np.log(i_lo), 1.0e-12)
                bv_V = float(vds[-2] + np.clip(frac, 0.0, 1.0) * (vds[-1] - vds[-2]))
            else:
                bv_V = float(vd)
            break

        # Adaptive step growth: grow smoothly when far from breakdown, tighten near I ~ 0.1
        if I_val > 0.1:
            step = min(step, max(5.0, 0.05 * vd))
        else:
            step = min(step * 1.4, vd_step_max)

    if not bv_reached:
        bv_V = float(max_vd)

    # Baliga FOM = BV^2 / Ron,sp [MW/cm^2] when Ron,sp is in mOhm*cm^2:
    # V^2 / (mOhm*cm^2) = 1e3 W/cm^2 = 1e-3 MW/cm^2
    bfom = (bv_V ** 2) / (ron_sp_mohm_cm2 * 1.0e3) if (np.isfinite(ron_sp_mohm_cm2) and ron_sp_mohm_cm2 > 0) else 0.0

    return BreakdownResult(
        bv_V=bv_V,
        bv_reached=bv_reached,
        max_vd_reached_V=max_vd,
        ron_ohm_mm=ron_ohm_mm,
        ron_sp_mohm_cm2=ron_sp_mohm_cm2,
        bfom_MW_cm2=bfom,
        vd_trace=np.asarray(vds, dtype=np.float64),
        ion_integral_trace=np.asarray(ions, dtype=np.float64),
        peak_ex_gate_MVcm=np.asarray(ex_g_l, dtype=np.float64),
        peak_ex_fp_MVcm=np.asarray(ex_f_l, dtype=np.float64),
        peak_e_channel_MVcm=np.asarray(ep_l, dtype=np.float64),
        x_um=mesh.x * 1.0e4,
        ex_profile_last_MVcm=last_ex,
        impact_model=impact_model,
        info={**info, "breakdown_mode": breakdown_mode, "substrate_grounded": spec.substrate_grounded, "last_psi_2d": last_psi_2d},
    )


@dataclass
class DynamicRonResult:
    """Dynamic on-resistance and current collapse metrics from transient trap pulse I-V."""

    ron_dc_ohm_mm: float
    ron_dyn_ohm_mm: float
    ron_ratio: float
    id_dc_mA_mm: float
    id_dyn_mA_mm: float
    current_collapse_pct: float
    t_s: np.ndarray
    id_trace_mA_mm: np.ndarray
    trap_occ_before: dict[str, float]
    trap_occ_after_stress: dict[str, float]
    trap_occ_at_meas: dict[str, float]
    converged: bool


def run_dynamic_ron_pulse(
    spec: GaNPowerSpec,
    vgs_on: float = 0.0,
    vds_meas: float = 1.0,
    vgs_stress: float = -6.0,
    vds_stress: float = 6.0,
    t_stress_s: float = 1.0e-3,
    t_edge_s: float = 1.0e-6,
    t_meas_s: float = 5.0e-6,
    quiescent_steady_state: bool = True,
    config: SolverConfig | None = None,
) -> DynamicRonResult:
    """Simulate double-pulse dynamic Ron / current collapse via SRH buffer trap rate dynamics.

    Validation status (Chang et al., Micromachines 16, 1034, 2025): UNVALIDATED.
    The simulated dynamic/DC Ron ratio stays near 1.02-1.03, versus the measured 1.27
    (C buffer) and 1.44 (C/Fe buffer). Root cause found: in the steady-state
    semi-insulating buffer, holes accumulate and screen the trapped negative charge,
    so the channel is hardly depleted after quiescent stress.

    Uses exact SRH capture/emission integration coupled with the heterojunction 2D solver:
      1. Fresh DC reference at (vgs_on, vds_meas) -> Ron,dc, Id,dc and initial occupancy f_t(0).
      2. Off-state quiescent stress at (vgs_stress, vds_stress) for t_stress_s -> local (n, p)
         and exact SRH capture/emission ODE integration for each buffer trap -> f_t(t_stress).
      3. Fast turn-on pulse to (vgs_on, vds_meas) after t_meas_s (partial thermal emission
         exp(-t_meas / tau_e)) with frozen trapped buffer charge acting as a virtual back-gate
         -> Ron,dyn, Ron,dyn / Ron,dc, and current collapse %.
    """
    from simtcad.constants import Q_E

    mesh, _ = build_gan_power_hemt(spec)
    cfg = config or SolverConfig(
        enable_srh=True,
        enable_incomplete_ionization=True,
        pin_floating_qfl=True,
        detect_floating_regions=False,
    )
    solver = make_solver(mesh, cfg)

    # 1. Fresh DC reference at (vgs_on, vds_meas)
    r_dc = solver.solve_bias({"gate": vgs_on, "drain": vds_meas})
    id_dc_mA_mm = abs(r_dc.currents.get("drain", 0.0)) * 100.0
    ron_dc = (vds_meas * 1000.0 / id_dc_mA_mm) if id_dc_mA_mm > 1.0e-6 else float("inf")

    vt = solver.V_T
    vth_n = 2.0e7  # GaN electron thermal velocity at 300 K [cm/s]
    vth_p = 1.0e7  # GaN hole thermal velocity at 300 K [cm/s]

    def _srh_rates_and_ss(n_a, p_a, active, energy_eV, sig_n, sig_p, ref):
        et_ec = energy_eV if ref == "Ec" else (solver.node_Eg[active] - energy_eV)
        n1 = solver.node_Nc[active] * np.exp(-et_ec / vt)
        p1 = solver.node_Nv[active] * np.exp(-(solver.node_Eg[active] - et_ec) / vt)
        cn = sig_n * vth_n
        cp = sig_p * vth_p
        en = cn * n1
        ep = cp * p1
        num = cn * n_a + ep
        den = np.maximum(cn * n_a + en + cp * p_a + ep, 1.0e-30)
        return num / den, den

    n_dc = r_dc.n.ravel()
    p_dc = r_dc.p.ravel()
    trap_names = [bt.name for bt in (mesh.bulk_traps or [])]
    ft_0_list: list[np.ndarray] = []
    occ_0: dict[str, float] = {}
    for k, (vol_t, conc, energy_eV, sig_n, sig_p, kind, ref) in enumerate(solver._bulk_trap_specs):
        active = vol_t > 0.0
        ft0, _ = _srh_rates_and_ss(n_dc[active], p_dc[active], active, energy_eV, sig_n, sig_p, ref)
        ft_0_list.append(ft0)
        tname = trap_names[k] if k < len(trap_names) else f"trap_{k}"
        occ_0[tname] = float(np.mean(ft0)) if ft0.size else 0.0

    # 2. Ramp to off-state quiescent stress (vgs_stress, vds_stress)
    vg_ramp = np.linspace(vgs_on, vgs_stress, max(4, int(abs(vgs_stress - vgs_on) / 1.5) + 1))
    r_st = r_dc
    for vg in vg_ramp[1:]:
        r_st = solver.solve_bias({"gate": float(vg), "drain": vds_meas})
    vd_ramp = np.linspace(vds_meas, vds_stress, max(3, int(abs(vds_stress - vds_meas) / 3.0) + 1))
    for vd in vd_ramp[1:]:
        r_st = solver.solve_bias({"gate": vgs_stress, "drain": float(vd)})

    n_st = r_st.n.ravel()
    p_st = r_st.p.ravel()
    ft_stress_list: list[np.ndarray] = []
    ft_meas_list: list[np.ndarray] = []
    occ_s: dict[str, float] = {}
    occ_m: dict[str, float] = {}

    for k, (vol_t, conc, energy_eV, sig_n, sig_p, kind, ref) in enumerate(solver._bulk_trap_specs):
        active = vol_t > 0.0
        ft_inf_s, rate_s = _srh_rates_and_ss(n_st[active], p_st[active], active, energy_eV, sig_n, sig_p, ref)
        # Exact SRH ODE integration over t_stress_s (or DC quiescent steady-state)
        if quiescent_steady_state:
            ft_s = ft_inf_s.copy()
        else:
            decay_s = np.exp(-np.minimum(rate_s * t_stress_s, 700.0))
            ft_s = ft_inf_s + (ft_0_list[k] - ft_inf_s) * decay_s
        ft_stress_list.append(ft_s)

        # Partial emission during turn-on measurement window t_meas_s at on-state (n_dc, p_dc)
        ft_inf_m, rate_m = _srh_rates_and_ss(n_dc[active], p_dc[active], active, energy_eV, sig_n, sig_p, ref)
        decay_m = np.exp(-np.minimum(rate_m * (t_edge_s + t_meas_s), 700.0))
        ft_m = ft_inf_m + (ft_s - ft_inf_m) * decay_m
        ft_meas_list.append(ft_m)

        tname = trap_names[k] if k < len(trap_names) else f"trap_{k}"
        occ_s[tname] = float(np.mean(ft_s)) if ft_s.size else 0.0
        occ_m[tname] = float(np.mean(ft_m)) if ft_m.size else 0.0

    # 3. Solve fast turn-on pulse with frozen trapped buffer charge
    solver_dyn = make_solver(mesh, cfg)
    frozen_q = solver_dyn.fixed_charge_full.copy()
    for k, (vol_t, conc, energy_eV, sig_n, sig_p, kind, ref) in enumerate(solver_dyn._bulk_trap_specs):
        active = vol_t > 0.0
        if kind == "acceptor":
            rho_q = -conc * ft_meas_list[k]
        else:
            rho_q = +conc * (1.0 - ft_meas_list[k])
        frozen_q[active] += Q_E * vol_t[active] * rho_q
    solver_dyn.fixed_charge_full = frozen_q
    solver_dyn._bulk_trap_specs = []
    r_dyn = solver_dyn.solve_bias({"gate": vgs_on, "drain": vds_meas})

    id_dyn_mA_mm = abs(r_dyn.currents.get("drain", 0.0)) * 100.0
    ron_dyn = (vds_meas * 1000.0 / id_dyn_mA_mm) if id_dyn_mA_mm > 1.0e-6 else float("inf")
    ron_ratio = ron_dyn / ron_dc if (np.isfinite(ron_dyn) and np.isfinite(ron_dc) and ron_dc > 0) else float("nan")
    collapse_pct = (1.0 - id_dyn_mA_mm / id_dc_mA_mm) * 100.0 if id_dc_mA_mm > 1.0e-6 else float("nan")

    t_arr = np.array([0.0, t_edge_s, t_edge_s + t_stress_s, 2.0 * t_edge_s + t_stress_s + t_meas_s])
    id_arr = np.array([id_dc_mA_mm, 0.0, 0.0, id_dyn_mA_mm])

    return DynamicRonResult(
        ron_dc_ohm_mm=ron_dc,
        ron_dyn_ohm_mm=ron_dyn,
        ron_ratio=ron_ratio,
        id_dc_mA_mm=id_dc_mA_mm,
        id_dyn_mA_mm=id_dyn_mA_mm,
        current_collapse_pct=collapse_pct,
        t_s=t_arr,
        id_trace_mA_mm=id_arr,
        trap_occ_before=occ_0,
        trap_occ_after_stress=occ_s,
        trap_occ_at_meas=occ_m,
        converged=bool(r_dc.converged and r_st.converged and r_dyn.converged),
    )
