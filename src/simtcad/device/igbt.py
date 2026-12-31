"""2D Field-Stop / Punch-Through IGBT structure builder, conductivity modulation
(ambipolar catenary profile), forward I-V / Vce(sat) vs lifetime, and turn-off
transient tail-current simulation (the turn-off simulation is experimental, unvalidated).

Clean-room implementation from original published papers:
  - R. N. Hall, "Power Rectifiers and Transistors," Proc. IRE, vol. 40, no. 11,
    pp. 1512-1518, Nov. 1952. DOI: 10.1109/JRPROC.1952.273990
  - A. Herlet, "The forward characteristic of silicon power rectifiers at high
    current densities," Solid-State Electron., vol. 11, no. 8, pp. 717-742,
    Aug. 1968. DOI: 10.1016/0038-1101(68)90053-1
  - B. J. Baliga, M. S. Adler, R. P. Love, P. V. Gray, and N. D. Zommer,
    "The Insulated Gate Transistor: A New Three-Terminal MOS-Controlled Bipolar
    Power Device," IEEE Trans. Electron Devices, vol. ED-31, no. 6,
    pp. 821-828, June 1984. DOI: 10.1109/T-ED.1984.21614
  - A. R. Hefner and D. L. Blackburn, "An analytical model for the steady-state
    and transient characteristics of the power insulated-gate bipolar
    transistor," Solid-State Electron., vol. 31, no. 10, pp. 1513-1532,
    Oct. 1988. DOI: 10.1016/0038-1101(88)90025-1
  - T. Laska, M. Munzer, F. Pfirsch, C. Schaeffer, and T. Schmidt, "The Field
    Stop IGBT (FS IGBT) - A New Power Device Concept with a Great Improvement
    Potential," Proc. ISPSD, pp. 355-358, May 2000.
    DOI: 10.1109/ISPSD.2000.856842
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import numpy as np

from simtcad.constants import Q_E, MaterialParams
from simtcad.device.physics import caughey_thomas_arrays
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.transient import (
    ConstantWaveform,
    RampWaveform,
    TransientConfig,
    TransientResult,
    TransientSolver2D,
)
from simtcad.geom.mesh2d import (
    Contact,
    Mesh2D,
    RegionType,
    graded_1d,
    merge_grid_segments,
)
from simtcad.materials import silicon_material, sio2_material


# ---------------------------------------------------------------------------
# First-principles Ambipolar Diffusion & Catenary Analytic Equations
# ---------------------------------------------------------------------------

def ambipolar_parameters(
    tau_n: float,
    tau_p: float,
    N_drift: float = 1.0e14,
    T: float = 300.0,
) -> dict[str, float]:
    """Compute high-level injection ambipolar transport parameters in Si.

    Under high-level injection (n ~ p >> N_D):
      - Ambipolar lifetime: tau_HL = tau_n + tau_p
      - Ambipolar diffusivity: D_a = 2 * D_n * D_p / (D_n + D_p)
      - Ambipolar diffusion length: L_a = sqrt(D_a * tau_HL)
    """
    mat = MaterialParams(T=T)
    vt = mat.V_T
    nd_arr = np.array([N_drift], dtype=np.float64)
    mu_n_arr, mu_p_arr = caughey_thomas_arrays(
        nd_arr,
        mat.mu_n_min, mat.mu_n_max, mat.Nref_n, mat.alpha_n,
        mat.mu_p_min, mat.mu_p_max, mat.Nref_p, mat.alpha_p,
    )
    mu_n = float(mu_n_arr[0])
    mu_p = float(mu_p_arr[0])
    D_n = vt * mu_n
    D_p = vt * mu_p
    D_a = 2.0 * D_n * D_p / (D_n + D_p)
    tau_hl = tau_n + tau_p
    L_a = math.sqrt(D_a * tau_hl)
    return {
        "mu_n": mu_n,
        "mu_p": mu_p,
        "D_n": D_n,
        "D_p": D_p,
        "D_a": D_a,
        "tau_hl": tau_hl,
        "L_a_cm": L_a,
        "L_a_um": L_a * 1.0e4,
    }


def ambipolar_catenary_profile(
    y_cm: np.ndarray,
    W_B_cm: float,
    L_a_cm: float,
    p_collector: float,
    p_emitter: float,
) -> np.ndarray:
    """Exact steady-state catenary carrier distribution in a high-level-injected
    n- drift region solving D_a * d^2p/dy^2 = p / tau_HL on y in [0, W_B]:

        p(y) = p_0 * sinh((W_B - y) / L_a) / sinh(W_B / L_a)
             + p_W * sinh(y / L_a) / sinh(W_B / L_a)

    (Hall 1952; Herlet 1968; Hefner & Blackburn 1988).
    """
    y = np.asarray(y_cm, dtype=np.float64)
    ratio = W_B_cm / max(L_a_cm, 1.0e-12)
    denom = math.sinh(min(ratio, 50.0))
    return (
        p_collector * np.sinh(np.clip((W_B_cm - y) / L_a_cm, -50.0, 50.0)) / denom
        + p_emitter * np.sinh(np.clip(y / L_a_cm, -50.0, 50.0)) / denom
    )


def analytic_pin_drift_drop(
    J_c: float,
    W_B_cm: float,
    L_a_cm: float,
    p_collector: float,
    p_emitter: float,
    mu_n: float,
    mu_p: float,
    ni: float = 1.0e10,
    V_T: float = 0.02585,
) -> dict[str, float]:
    """Analytic forward voltage drop of the conductivity-modulated PiN section
    of an IGBT (junction drop V_j + modulated drift drop V_drift).
    """
    y = np.linspace(0.0, W_B_cm, 300)
    p_y = ambipolar_catenary_profile(y, W_B_cm, L_a_cm, p_collector, p_emitter)
    v_drift = float(np.trapezoid(J_c / (Q_E * (mu_n + mu_p) * np.maximum(p_y, 1.0e10)), y))
    p_end = math.sqrt(max(p_collector * max(p_emitter, 1.0e12), ni * ni))
    v_j = 2.0 * V_T * math.log(max(p_end / ni, 1.0))
    return {
        "V_j": v_j,
        "V_drift": v_drift,
        "V_pin_total": v_j + v_drift,
    }


# ---------------------------------------------------------------------------
# 2D Field-Stop / Punch-Through IGBT Structure Builder
# ---------------------------------------------------------------------------

def build_igbt_2d(
    W_drift_um: float = 60.0,
    L_fs_um: float = 4.0,
    L_pcol_um: float = 2.0,
    W_cell_um: float = 10.0,
    W_pbody_um: float = 5.0,
    d_pbody_um: float = 2.5,
    L_ch_um: float = 1.5,
    W_short_um: float = 2.3,
    d_nemit_um: float = 0.5,
    t_ox_nm: float = 60.0,
    N_pcol: float = 5.0e17,
    N_fs: float = 1.0e16,
    N_drift: float = 1.0e14,
    N_pbody: float = 6.0e16,
    N_pwell: float = 1.0e18,
    N_nemit: float = 1.0e19,
    tau_n: float = 1.0e-6,
    tau_p: float = 1.0e-6,
    workfunction_shift: float = -0.35,
    nx_cell: int = 34,
    ny_drift: int = 28,
    width_cm: float = 1.0,
) -> Mesh2D:
    """Build a 2D planar Field-Stop (FS) IGBT half-cell mesh.

    Vertical structure (bottom y = 0 -> top y = H_si + t_ox):
      - [0, L_pcol]: p+ collector ("collector" ohmic contact at y = 0)
      - [L_pcol, L_pcol + L_fs]: n field-stop (buffer) layer (omit if L_fs <= 0)
      - [L_pcol + L_fs, H_si]: n- drift region (thickness W_drift_um)
      - Top left [0, W_pbody] x [H_si - d_pbody, H_si]: p-body
      - Embedded [W_short, W_pbody - L_ch] x [H_si - d_nemit, H_si]: n+ emitter
      - Top [H_si, H_si + t_ox]: SiO2 gate oxide ("gate" contact over channel + JFET)
      - Top "emitter" ohmic contact at y = H_si shorting p-body and n+ emitter.
    """
    W_cell = W_cell_um * 1.0e-4
    W_pb = W_pbody_um * 1.0e-4
    W_sh = W_short_um * 1.0e-4
    x_emit_r = (W_pbody_um - L_ch_um) * 1.0e-4
    L_pc = L_pcol_um * 1.0e-4
    L_fs = max(L_fs_um, 0.0) * 1.0e-4
    W_dr = W_drift_um * 1.0e-4
    d_pb = d_pbody_um * 1.0e-4
    d_ne = d_nemit_um * 1.0e-4
    t_ox = t_ox_nm * 1.0e-7

    H_si = L_pc + L_fs + W_dr

    # Lateral x-mesh: refined in MOS channel [x_emit_r, W_pb] and near p-body edge
    nx1 = max(5, nx_cell // 6)
    nx2 = max(6, nx_cell // 5)
    nx3 = max(10, nx_cell // 3)
    nx4 = max(8, nx_cell - nx1 - nx2 - nx3)
    x_s1 = np.linspace(0.0, W_sh, nx1)
    x_s2 = np.linspace(W_sh, x_emit_r, nx2)
    x_ch = x_emit_r + graded_1d(0.0, 0.5 * (W_pb - x_emit_r), nx3 // 2 + 1, bias=1.3)
    x_ch2 = W_pb - graded_1d(0.0, 0.5 * (W_pb - x_emit_r), nx3 - nx3 // 2 + 1, bias=1.3)[::-1]
    x_jfet = W_pb + graded_1d(0.0, W_cell - W_pb, nx4, bias=1.4)
    x = merge_grid_segments([x_s1, x_s2, x_ch, x_ch2, x_jfet])

    # Vertical y-mesh: refined at collector/FS junction, drift/p-body, and Si/SiO2 channel
    y_pc = L_pc - graded_1d(0.0, L_pc, 6, bias=1.5)[::-1]
    segs = [y_pc]
    if L_fs > 0.0:
        y_fs = L_pc + np.linspace(0.0, L_fs, 6)
        segs.append(y_fs)
    y_dr_bot = L_pc + L_fs
    y_pb_bot = H_si - d_pb
    y_dr = y_dr_bot + graded_1d(0.0, 0.5 * (y_pb_bot - y_dr_bot), ny_drift // 2 + 1, bias=1.5)
    y_dr2 = y_pb_bot - graded_1d(0.0, 0.5 * (y_pb_bot - y_dr_bot), ny_drift - ny_drift // 2 + 1, bias=1.5)[::-1]
    y_pb = y_pb_bot + np.linspace(0.0, d_pb - d_ne, 6)
    y_surf = H_si - graded_1d(0.0, d_ne, 10, bias=2.2)[::-1]
    y_ox = np.linspace(H_si, H_si + t_ox, 4)
    segs.extend([y_dr, y_dr2, y_pb, y_surf, y_ox])
    y = merge_grid_segments(segs)

    nx, ny = x.size, y.size
    iy_iface = int(np.argmin(np.abs(y - H_si)))

    cell_region = np.full((ny - 1, nx - 1), RegionType.SILICON, dtype=np.int32)
    cell_region[iy_iface:, :] = RegionType.OXIDE

    X, Y = np.meshgrid(x, y)
    in_si = Y <= H_si + 1.0e-12

    # Base n- drift doping
    net = np.where(in_si, N_drift, 0.0)
    # Field-stop n buffer
    if L_fs > 0.0:
        in_fs = in_si & (Y >= L_pc - 1.0e-12) & (Y <= L_pc + L_fs + 1.0e-12)
        net = np.where(in_fs, N_fs, net)
    # Bottom p+ collector
    in_pc = in_si & (Y <= L_pc + 1.0e-12)
    net = np.where(in_pc, -N_pcol, net)
    # Top p-body (MOS channel region) + deep p+ well under emitter short to suppress latch-up
    in_pb = in_si & (X <= W_pb + 1.0e-12) & (Y >= H_si - d_pb - 1.0e-12)
    net = np.where(in_pb, -N_pbody, net)
    in_pwell = in_si & (X <= x_emit_r + 1.0e-12) & (Y >= H_si - d_pb - 1.0e-12)
    net = np.where(in_pwell, -N_pwell, net)
    # Top n+ emitter inside p-body
    in_ne = (
        in_si
        & (X >= W_sh - 1.0e-12)
        & (X <= x_emit_r + 1.0e-12)
        & (Y >= H_si - d_ne - 1.0e-12)
    )
    net = np.where(in_ne, N_nemit, net)
    tot = np.abs(net)

    # Contacts
    col_idx = np.arange(nx, dtype=np.int64)
    # Emitter contact shorts p-body (0..W_sh) and n+ emitter (W_sh..x_emit_r - 0.3um)
    x_emit_c_end = max(W_sh + 0.5 * (x_emit_r - W_sh), x_emit_r - 0.3e-4)
    emit_xs = np.where(x <= x_emit_c_end + 1.0e-12)[0]
    emit_idx = (iy_iface * nx + emit_xs).astype(np.int64)
    # Gate contact on top of oxide covering channel + JFET accumulation region
    x_gate_start = max(x_emit_r - 0.2e-4, x_emit_c_end + 0.1e-4)
    gate_xs = np.where(x >= x_gate_start - 1.0e-12)[0]
    gate_idx = ((ny - 1) * nx + gate_xs).astype(np.int64)

    contacts = {
        "collector": Contact(name="collector", kind="ohmic", node_indices=col_idx),
        "emitter": Contact(name="emitter", kind="ohmic", node_indices=emit_idx),
        "gate": Contact(
            name="gate",
            kind="gate",
            node_indices=gate_idx,
            workfunction_shift=workfunction_shift,
        ),
    }

    si_mat = replace(silicon_material(), tau_n=tau_n, tau_p=tau_p)
    materials = {
        RegionType.SILICON: si_mat,
        RegionType.OXIDE: sio2_material(),
    }

    return Mesh2D(
        x=x,
        y=y,
        cell_region=cell_region,
        net_doping=net,
        total_doping=tot,
        contacts=contacts,
        width=width_cm,
        region_materials=materials,
    )


# ---------------------------------------------------------------------------
# Forward I-V, Conductivity Modulation, and Turn-Off Tail Simulation
# ---------------------------------------------------------------------------

@dataclass
class IGBTForwardResult:
    """Steady-state forward conduction result of a 2D FS-IGBT."""

    v_ce: np.ndarray
    j_c: np.ndarray            # Collector current density [A/cm^2]
    v_ce_sat_100: float        # V_CE(sat) at J_C = 100 A/cm^2 [V] (NaN if not reached)
    tau_n: float
    tau_p: float
    tau_hl: float
    y_drift_um: np.ndarray     # Vertical cutline inside n- drift region [um]
    n_drift: np.ndarray        # Electron concentration along drift cutline [cm^-3]
    p_drift: np.ndarray        # Hole concentration along drift cutline [cm^-3]
    p_catenary: np.ndarray     # Analytic ambipolar catenary profile [cm^-3]
    catenary_rel_rmse: float   # Relative RMSE between 2D p(y) and analytic catenary
    L_a_um: float
    v_ce_profile: float        # V_CE at which the carrier profile was extracted


def simulate_igbt_forward(
    tau_n: float = 1.0e-6,
    tau_p: float = 1.0e-6,
    v_ge: float = 15.0,
    v_ce_max: float = 3.5,
    n_vce: int = 24,
    enable_auger: bool = True,
    W_drift_um: float = 60.0,
    L_fs_um: float = 4.0,
    N_drift: float = 1.0e14,
) -> tuple[IGBTForwardResult, DeviceSolver2D]:
    """Run 2D FS-IGBT forward I_C-V_CE sweep and extract V_CE(sat) and
    conductivity-modulation catenary carrier profile.
    """
    mesh = build_igbt_2d(
        W_drift_um=W_drift_um,
        L_fs_um=L_fs_um,
        N_drift=N_drift,
        tau_n=tau_n,
        tau_p=tau_p,
    )
    cfg = SolverConfig(
        mobility_model="caughey_thomas",
        enable_srh=True,
        enable_auger=enable_auger,
        enable_incomplete_ionization=False,
        adaptive_bias_step=True,
        max_bisect_depth=6,
        max_newton_iter=50,
    )
    solver = DeviceSolver2D(mesh, config=cfg)
    solver.solve_equilibrium()

    # Ramp gate to v_ge at V_CE = 0
    for vg in np.linspace(0.0, v_ge, 8)[1:]:
        r = solver.solve_bias({"collector": 0.0, "emitter": 0.0, "gate": float(vg)})
        if not r.converged:
            raise RuntimeError(f"IGBT gate ramp failed at V_GE={vg:.2f} V")

    area_cm2 = float(mesh.x[-1] - mesh.x[0]) * mesh.width
    v_grid = np.linspace(0.0, v_ce_max, n_vce)
    v_list: list[float] = [0.0]
    j_list: list[float] = [0.0]

    # Store snapshot nearest J_C = 100 A/cm^2 (or highest converged V_CE)
    best_snap = None
    best_dist = 1.0e30
    target_j = 100.0

    for vc in v_grid[1:]:
        r = solver.solve_bias({"collector": float(vc), "emitter": 0.0, "gate": v_ge})
        if not r.converged:
            # Try one midpoint step
            vc_prev = v_list[-1]
            rm = solver.solve_bias({"collector": 0.5 * (vc_prev + float(vc)), "emitter": 0.0, "gate": v_ge})
            if rm.converged:
                r = solver.solve_bias({"collector": float(vc), "emitter": 0.0, "gate": v_ge})
            if not r.converged:
                break
        jc = abs(r.currents["collector"]) / area_cm2
        v_list.append(float(vc))
        j_list.append(float(jc))
        if abs(jc - target_j) < best_dist:
            best_dist = abs(jc - target_j)
            best_snap = (float(vc), solver.n.copy(), solver.p.copy())

    v_arr = np.array(v_list, dtype=np.float64)
    j_arr = np.array(j_list, dtype=np.float64)

    # Interpolate V_CE(sat) at J_C = 100 A/cm^2
    if np.any(j_arr >= target_j):
        idx = int(np.argmax(j_arr >= target_j))
        if idx == 0:
            v_sat = float(v_arr[0])
        else:
            f = (target_j - j_arr[idx - 1]) / max(j_arr[idx] - j_arr[idx - 1], 1.0e-30)
            v_sat = float(v_arr[idx - 1] + f * (v_arr[idx] - v_arr[idx - 1]))
    else:
        v_sat = float("nan")

    # Extract 1D vertical carrier profile along the JFET/drift symmetry line (x = W_cell)
    assert best_snap is not None
    v_prof, n_snap, p_snap = best_snap
    nx, ny = mesh.nx, mesh.ny
    n2d = n_snap.reshape(ny, nx)
    p2d = p_snap.reshape(ny, nx)
    ix_cut = nx - 1  # center of JFET / drift conduction column

    # Interior n- drift region: exclude FS/collector edge and top p-body/accumulation 3 um margin
    y_um = mesh.y * 1.0e4
    y_lo_um = 2.0 + L_fs_um + 2.0
    y_hi_um = 2.0 + L_fs_um + W_drift_um - 4.0
    mask = (y_um >= y_lo_um) & (y_um <= y_hi_um)
    y_dr_um = y_um[mask]
    y_rel_cm = (y_dr_um - y_dr_um[0]) * 1.0e-4
    W_eff_cm = float(y_rel_cm[-1])

    n_dr = n2d[mask, ix_cut]
    p_dr = p2d[mask, ix_cut]

    amb = ambipolar_parameters(tau_n=tau_n, tau_p=tau_p, N_drift=N_drift)
    p_cat = ambipolar_catenary_profile(
        y_rel_cm,
        W_B_cm=W_eff_cm,
        L_a_cm=amb["L_a_cm"],
        p_collector=float(p_dr[0]),
        p_emitter=float(p_dr[-1]),
    )
    rel_rmse = float(np.sqrt(np.mean((p_dr - p_cat) ** 2)) / max(np.mean(p_dr), 1.0))

    res = IGBTForwardResult(
        v_ce=v_arr,
        j_c=j_arr,
        v_ce_sat_100=v_sat,
        tau_n=tau_n,
        tau_p=tau_p,
        tau_hl=amb["tau_hl"],
        y_drift_um=y_dr_um - (2.0 + L_fs_um),
        n_drift=n_dr,
        p_drift=p_dr,
        p_catenary=p_cat,
        catenary_rel_rmse=rel_rmse,
        L_a_um=amb["L_a_um"],
        v_ce_profile=v_prof,
    )
    return res, solver


@dataclass
class IGBTTurnOffResult:
    """Voltage-clamped IGBT turn-off transient result with tail current extraction (experimental, unvalidated)."""

    t_us: np.ndarray
    j_c: np.ndarray
    v_ge: np.ndarray
    j_initial: float
    tau_tail_us: float
    tau_hl_us: float
    converged: bool


def simulate_igbt_turnoff(
    tau_n: float = 0.5e-6,
    tau_p: float = 0.5e-6,
    v_ge_on: float = 15.0,
    v_ce_clamp: float = 2.5,
    t_fall_s: float = 50.0e-9,
    t_end_s: float | None = None,
    W_drift_um: float = 60.0,
    L_fs_um: float = 4.0,
) -> IGBTTurnOffResult:
    """Simulate voltage-clamped turn-off of a 2D FS-IGBT using TransientSolver2D.

    Status: experimental, unvalidated. Not included in published benchmark results.

    Ramps V_GE from v_ge_on -> 0 V over t_fall_s while holding V_CE = v_ce_clamp,
    capturing the fast MOS channel shut-off followed by the recombination-limited
    bipolar tail current (Hefner & Blackburn 1988).
    """
    tau_hl = tau_n + tau_p
    if t_end_s is None:
        t_end_s = max(3.0 * tau_hl, 1.5e-6)

    mesh = build_igbt_2d(
        W_drift_um=W_drift_um,
        L_fs_um=L_fs_um,
        tau_n=tau_n,
        tau_p=tau_p,
        nx_cell=28,
        ny_drift=22,
    )
    cfg = SolverConfig(
        mobility_model="caughey_thomas",
        enable_srh=True,
        enable_auger=True,
        enable_incomplete_ionization=False,
        adaptive_bias_step=True,
        max_newton_iter=50,
    )
    solver = DeviceSolver2D(mesh, config=cfg)
    solver.solve_equilibrium()
    for vg in np.linspace(0.0, v_ge_on, 6)[1:]:
        solver.solve_bias({"collector": 0.0, "emitter": 0.0, "gate": float(vg)})
    for vc in np.linspace(0.0, v_ce_clamp, 10)[1:]:
        r = solver.solve_bias({"collector": float(vc), "emitter": 0.0, "gate": v_ge_on})
        if not r.converged:
            raise RuntimeError(f"IGBT turn-off DC init failed at V_CE={vc:.2f} V")

    area_cm2 = float(mesh.x[-1] - mesh.x[0]) * mesh.width
    t_delay = 20.0e-9
    tcfg = TransientConfig(
        method="bdf1",
        t_start=0.0,
        t_end=t_end_s,
        dt_init=2.0e-9,
        dt_min=1.0e-12,
        dt_max=max(tau_hl / 25.0, 20.0e-9),
        max_steps=400,
        snapshot_stride=0,
    )
    tsolver = TransientSolver2D(solver, config=tcfg)
    biases = {
        "collector": ConstantWaveform(v_ce_clamp),
        "emitter": ConstantWaveform(0.0),
        "gate": RampWaveform(v_start=v_ge_on, v_end=0.0, t_start=t_delay, t_end=t_delay + t_fall_s),
    }
    tres: TransientResult = tsolver.run(biases, initialize_dc=False)

    t_us = tres.t * 1.0e6
    j_c = np.abs(tres.currents["collector"]) / area_cm2
    v_ge = tres.biases["gate"]
    j_init = float(j_c[0])

    # Fit exponential decay time constant in the tail window after gate shutoff
    t_tail_start = (t_delay + t_fall_s + 0.15 * tau_hl) * 1.0e6
    t_tail_end = (t_delay + t_fall_s + 1.8 * tau_hl) * 1.0e6
    tail_mask = (t_us >= t_tail_start) & (t_us <= t_tail_end) & (j_c > 1.0e-4 * max(j_init, 1.0e-6))
    if np.sum(tail_mask) >= 4:
        slope, _ = np.polyfit(t_us[tail_mask], np.log(j_c[tail_mask]), 1)
        tau_tail_us = float(-1.0 / slope) if slope < -1.0e-6 else float("nan")
    else:
        tau_tail_us = float("nan")

    return IGBTTurnOffResult(
        t_us=t_us,
        j_c=j_c,
        v_ge=v_ge,
        j_initial=j_init,
        tau_tail_us=tau_tail_us,
        tau_hl_us=tau_hl * 1.0e6,
        converged=bool(tres.t[-1] >= 0.95 * t_end_s),
    )
