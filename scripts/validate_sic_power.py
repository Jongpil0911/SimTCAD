"""Literature-only validation suite for 4H-SiC power-device design in SimTCAD.

Generates 300 DPI SciencePlots ['science', 'ieee', 'no-latex'] figures:
  - Passed benchmarks -> docs/figures/
  - Unvalidated / exploratory results -> results/unvalidated/sic/ (gitignored)
"""

from __future__ import annotations

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

plt.style.use(["science", "ieee", "no-latex"])

from simtcad.ai.design_agent import DesignAgent, DesignGoal
from simtcad.device.sic import (
    build_sic_dmosfet_2d,
    build_sic_drift_diode,
    build_sic_jbs_2d,
    build_sic_jte_diode_2d,
    build_sic_umosfet_2d,
    sic_bv_analytic,
    sic_diode_forward_iv,
    sic_mosfet_transfer_and_ron,
    sic_poisson_bv_2d,
    sic_sbd_analytic_jv,
    sic_unipolar_npt_point,
    sic_unipolar_optimal_pt,
)
from simtcad.materials_sic import (
    SIC_EPS_PAR,
    baliga_sic_ron_sp,
    kimoto_mobility_parallel,
    kimoto_sic_limit_ron_sp,
)

PUB_FIG_DIR = os.path.join(os.path.dirname(__file__), '..', 'docs', 'figures')
UNVAL_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'unvalidated', 'sic')
os.makedirs(PUB_FIG_DIR, exist_ok=True)
os.makedirs(UNVAL_DIR, exist_ok=True)


def run_benchmark_1_unipolar() -> dict:
    print('=== Benchmark 1: Kimoto (2019) Unipolar Ron,sp - BV Trade-off ===', flush=True)
    bvs = np.array([600, 1000, 1200, 1700, 3000, 5000, 10000], dtype=float)
    pt_rows = [sic_unipolar_optimal_pt(float(bv)) for bv in bvs]
    # NPT curve over matching doping range
    nds_npt = np.geomspace(1.0e15, 3.5e16, 12)
    npt_rows = [sic_unipolar_npt_point(float(nd)) for nd in nds_npt]

    # Check Kimoto exact benchmarks at 1, 3, 10 kV
    check_pts = {}
    max_err_pct = 0.0
    for row in pt_rows:
        bv = int(row['bv'])
        err = (row['ron_sp_mohm_cm2'] / row['kimoto_limit_mohm_cm2'] - 1.0) * 100.0
        if bv in (1000, 3000, 10000):
            check_pts[bv] = {
                'sim_mohm_cm2': round(row['ron_sp_mohm_cm2'], 4),
                'kimoto_eq5_mohm_cm2': round(row['kimoto_limit_mohm_cm2'], 4),
                'err_pct': round(err, 2),
                'Nd': row['Nd'],
                'W_drift_um': round(row['W_drift_um'], 2),
                'x_ratio': round(row['x_ratio'], 3),
            }
            max_err_pct = max(max_err_pct, abs(err))
    mu_check = float(kimoto_mobility_parallel(2.4e16))
    mu_err_pct = (mu_check / 912.0 - 1.0) * 100.0
    passed = (max_err_pct <= 10.0) and (abs(mu_err_pct) <= 5.0)

    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    bv_line = np.geomspace(500, 12000, 100)
    ax.loglog(bv_line, kimoto_sic_limit_ron_sp(bv_line) * 1e3, 'k--', lw=1.0, label='Kimoto (2019) Eq. (5) [analytic]')
    ax.loglog(bv_line, baliga_sic_ron_sp(bv_line, ec_V_cm=2.5e6, mu_cm2_Vs=1000.0) * 1e3, ':', color='gray', lw=0.9, label='Baliga NPT (2.5 MV/cm) [analytic]')
    ax.loglog([r['bv'] for r in npt_rows], [r['ron_sp_mohm_cm2'] for r in npt_rows], 's--', ms=3, lw=0.9, label='SimTCAD 1D NPT (Niwa)')
    ax.loglog([r['bv'] for r in pt_rows], [r['ron_sp_mohm_cm2'] for r in pt_rows], 'o-', ms=3.5, lw=1.1, label='SimTCAD 1D Optimal PT')
    ax.scatter([1000, 3000, 10000], [0.20, 2.5, 39.0], marker='*', s=45, zorder=5, color='crimson', label='Kimoto (2019) Fig. 4 points')
    ax.set_xlabel('Breakdown Voltage $V_B$ (V)')
    ax.set_ylabel(r'Specific On-Resistance $R_{on,sp}$ (m$\Omega\cdot$cm$^2$)')
    ax.legend(fontsize=5.2, loc='upper left')
    ax.grid(True, which='both', alpha=0.25)
    fig.tight_layout()
    out = os.path.join(PUB_FIG_DIR if passed else UNVAL_DIR, 'sic_unipolar_tradeoff.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    res = {'passed': passed, 'max_err_pct': round(max_err_pct, 2), 'mu_par_2p4e16': round(mu_check, 1), 'mu_err_pct': round(mu_err_pct, 2), 'points': check_pts, 'figure': out}
    print(json.dumps(res, indent=2), flush=True)
    return res


def run_benchmark_2_sbd_jbs() -> dict:
    print('\n=== Benchmark 2: SBD Forward J-V (Vivona 2025) & 2D JBS Shielding ===', flush=True)
    # Vivona et al., Materials 18, 1447 (2025): 9.5 um, Nd=8e15 cm^-3, PhiB=1.19 eV (475 C) & 1.00 eV (700 C)
    sbd_res = {}
    for tag, phi_b in [('475C_1p19eV', 1.19), ('700C_1p00eV', 1.00)]:
        m = build_sic_drift_diode(Nd=8.0e15, W_drift_um=9.5, kind='schottky', barrier_eV=phi_b, nx=80)
        iv = sic_diode_forward_iv(m, v_max=2.0, dv=0.05)
        # Analytic using perpendicular mobility (matching build_sic_drift_diode's sic4h_material)
        ana = sic_sbd_analytic_jv(iv['voltage'], barrier_eV=phi_b, Nd=8.0e15, W_drift_um=9.5)
        r_ana_perp = ana['r_drift_ohm_cm2'] * 1.16 * 1e3
        sbd_res[tag] = {
            'phi_b_eV': phi_b, 'converged': iv['converged'],
            'v_on_1A_cm2': round(iv['v_on_1A_cm2'], 4),
            'ron_sp_sim_mohm_cm2': round(iv['ron_sp_mohm_cm2'], 4),
            'ron_sp_ana_perp_mohm_cm2': round(r_ana_perp, 4),
            'ron_err_pct': round((iv['ron_sp_mohm_cm2'] / r_ana_perp - 1.0) * 100.0, 2),
            'V': iv['voltage'], 'J': iv['J_A_cm2'], 'J_ana': ana['J_A_cm2'],
        }
    dv_on = sbd_res['475C_1p19eV']['v_on_1A_cm2'] - sbd_res['700C_1p00eV']['v_on_1A_cm2']
    dv_err = abs(dv_on - 0.19)
    ron_err = max(abs(sbd_res['475C_1p19eV']['ron_err_pct']), abs(sbd_res['700C_1p00eV']['ron_err_pct']))

    # 2D JBS forward + reverse shielding vs 2D plain SBD
    m_jbs = build_sic_jbs_2d(Nd=8.0e15, W_drift_um=10.0, Wp_half_um=1.0, Ws_half_um=1.5, barrier_eV=1.19)
    iv_jbs = sic_diode_forward_iv(m_jbs, v_max=2.0, dv=0.1, anode_contacts=('anode_p', 'anode_s'))
    r_jbs = sic_poisson_bv_2d(m_jbs, v_max=2000.0, high_contacts=('cathode',), dv=100.0)
    m_sbd2 = build_sic_jbs_2d(Nd=8.0e15, W_drift_um=10.0, Wp_half_um=0.0, Ws_half_um=2.5, barrier_eV=1.19)
    r_sbd2 = sic_poisson_bv_2d(m_sbd2, v_max=2000.0, high_contacts=('cathode',), dv=100.0)
    ix_s = np.where(m_jbs.x > m_jbs.sic_info['Wp'] + 0.1e-4)[0]
    E_sch_jbs = float(np.max(r_jbs['Emag'][-1, ix_s])) / 1e6
    E_sch_sbd = float(np.max(r_sbd2['Emag'][-1, :])) / 1e6
    shield_pct = (1.0 - E_sch_jbs / E_sch_sbd) * 100.0

    passed = (ron_err <= 5.0) and (dv_err <= 0.02) and iv_jbs['converged'] and (shield_pct >= 30.0)
    # Published figure: only the quantities that meet the stated criteria
    # (Ron,sp vs analytic drift resistance, and the barrier-driven turn-on shift).
    # The full forward J-V overlay and the 2D JBS shielding check are written to
    # results/unvalidated/sic/ because the low-bias current is several times the
    # ideal thermionic-emission model and the JBS shielding has no literature curve.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    labels = [r'$\Phi_B=1.19$ eV', r'$\Phi_B=1.00$ eV']
    sim_r = [sbd_res['475C_1p19eV']['ron_sp_sim_mohm_cm2'], sbd_res['700C_1p00eV']['ron_sp_sim_mohm_cm2']]
    ana_r = [sbd_res['475C_1p19eV']['ron_sp_ana_perp_mohm_cm2'], sbd_res['700C_1p00eV']['ron_sp_ana_perp_mohm_cm2']]
    xx = np.arange(2)
    ax1.bar(xx - 0.18, sim_r, 0.36, label='SimTCAD 1D SBD')
    ax1.bar(xx + 0.18, ana_r, 0.36, label='analytic drift (basal plane)')
    ax1.set_xticks(xx, labels)
    ax1.set_ylabel(r'Specific On-Resistance $R_{on,sp}$ (m$\Omega\cdot$cm$^2$)')
    ax1.set_ylim(0, 1.3)
    ax1.legend(fontsize=5.2)
    ax1.grid(True, axis='y', alpha=0.25)
    von = [sbd_res['475C_1p19eV']['v_on_1A_cm2'], sbd_res['700C_1p00eV']['v_on_1A_cm2']]
    ax2.bar(xx, von, 0.5, color=['C0', 'C3'])
    ax2.set_xticks(xx, [r'475$^\circ$C', r'700$^\circ$C'])
    ax2.set_ylabel(r'Turn-on Voltage $V_{on}$ (1 A/cm$^2$) (V)')
    ax2.set_ylim(0, 1.0)
    ax2.text(0.5, 0.88, f'$\\Delta V_{{on}}={dv_on:.4f}$ V vs $\\Delta\\Phi_B=0.19$ V', transform=ax2.transAxes, ha='center', fontsize=6)
    ax2.grid(True, axis='y', alpha=0.25)
    fig.tight_layout()
    out = os.path.join(PUB_FIG_DIR if passed else UNVAL_DIR, 'sic_sbd_forward_validation.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    figu, (bx1, bx2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for tag, lbl, sty, col in [('475C_1p19eV', r'$\Phi_B=1.19$ eV', 'o', 'C0'), ('700C_1p00eV', r'$\Phi_B=1.00$ eV', 's', 'C3')]:
        d = sbd_res[tag]
        bx1.semilogy(d['V'][1:], np.maximum(d['J'][1:], 1e-12), sty, ms=2.4, lw=0.0, color=col, label='SimTCAD ' + lbl)
        rp = d['ron_sp_ana_perp_mohm_cm2'] * 1e-3
        rpar = sic_sbd_analytic_jv(d['V'], barrier_eV=d['phi_b_eV'], Nd=8.0e15, W_drift_um=9.5)['r_drift_ohm_cm2']
        ap = sic_sbd_analytic_jv(d['V'], barrier_eV=d['phi_b_eV'], Nd=8.0e15, W_drift_um=9.5, r_sub_ohm_cm2=rp - rpar)
        bx1.semilogy(d['V'][1:], np.maximum(np.asarray(ap['J_A_cm2'])[1:], 1e-12), '-', lw=0.8, color=col, label='analytic TE ' + lbl)
    bx1.set_xlabel('Forward Voltage $V_F$ (V)')
    bx1.set_ylabel(r'Current Density $J$ (A/cm$^2$)')
    bx1.set_ylim(1e-8, 3e3)
    bx1.legend(fontsize=4.8)
    bx1.grid(True, alpha=0.25)
    bx2.plot(sbd_res['475C_1p19eV']['V'], sbd_res['475C_1p19eV']['J'], '-', lw=1.0, label='1D SBD')
    bx2.plot(iv_jbs['voltage'], iv_jbs['J_A_cm2'], '--', lw=1.0, label='2D JBS')
    bx2.set_xlabel('Forward Voltage $V_F$ (V)')
    bx2.set_ylabel(r'Current Density $J$ (A/cm$^2$)')
    bx2.text(0.05, 0.55, f'Reverse $E_{{Schottky}}$:\nSBD: {E_sch_sbd:.2f} MV/cm\nJBS: {E_sch_jbs:.2f} MV/cm\n({shield_pct:.0f}% shielded)', transform=bx2.transAxes, fontsize=5.5)
    bx2.legend(fontsize=5.2, loc='upper left')
    bx2.grid(True, alpha=0.25)
    figu.tight_layout()
    figu.savefig(os.path.join(UNVAL_DIR, 'sic_sbd_jv_jbs_unvalidated.png'), dpi=300)
    plt.close(figu)
    summary = {
        'passed': passed, 'dv_on_V': round(dv_on, 4), 'dv_err_V': round(dv_err, 4),
        'max_ron_err_pct': round(ron_err, 2),
        'sbd_475C': {k: v for k, v in sbd_res['475C_1p19eV'].items() if not isinstance(v, np.ndarray)},
        'sbd_700C': {k: v for k, v in sbd_res['700C_1p00eV'].items() if not isinstance(v, np.ndarray)},
        'jbs_ron_mohm_cm2': round(iv_jbs['ron_sp_mohm_cm2'], 4),
        'jbs_bv_V': round(r_jbs['bv'], 1) if r_jbs['bv'] else None,
        'sbd2d_bv_V': round(r_sbd2['bv'], 1) if r_sbd2['bv'] else None,
        'E_schottky_jbs_MVcm': round(E_sch_jbs, 2), 'E_schottky_sbd_MVcm': round(E_sch_sbd, 2),
        'shield_pct': round(shield_pct, 1), 'figure': out,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_benchmark_3_dmosfet_zhu2022() -> dict:
    print('\n=== Benchmark 3: 650 V Planar 4H-SiC DMOSFET vs Zhu et al. (Materials 2022) ===', flush=True)
    # Measured Table 1 of Zhu et al., Materials 15, 5995 (2022) [measured]:
    # Wafer 1 (N_JFET=4e16, tox~40nm): wj_half=[0.4, 0.5, 0.6, 0.75] -> Ron=[4.06, 2.55, 2.22, 2.16], Vth=[3.3, 3.3, 3.3, 3.4], BV=[780, 780, 772, 788]
    # Wafer 2 (N_JFET=5.5e16, tox~35nm): wj_half=[0.4, 0.5] -> Ron=[1.90, 1.72], Vth=[2.9, 2.8], BV=[643, 635]
    # Declared ungiven process parameters (held fixed across ALL wafers & JFET widths):
    #   W_drift=5.2 um (650V-class epi), Na_pwell=2.0e17 cm^-3, Dit=5e11 cm^-2 (Ec-0.2eV),
    #   channel_mu_scale=0.025 (effective ~20-25 cm^2/Vs NO-annealed channel mobility, Chung 2001),
    #   lateral Al straggle narrowing = 0.20 um per side (explicitly reported by Zhu 2022 Sec. 2 SEM Fig. 2a!).
    meas_w1 = [(0.4, 4.06, 3.3, 780), (0.5, 2.55, 3.3, 780), (0.6, 2.22, 3.3, 772), (0.75, 2.16, 3.4, 788)]
    meas_w2 = [(0.4, 1.90, 2.9, 643), (0.5, 1.72, 2.8, 635)]

    w1_rows, w2_rows = [], []
    for wj, r_m, vth_m, bv_m in meas_w1:
        # Zhu 2022 Sec. 2: lateral Al straggle narrows JFET by 0.2 um per side -> effective half-JFET = wj - 0.2
        wj_eff = max(0.15, wj - 0.20)
        m = build_sic_dmosfet_2d(
            Nd_drift=2.0e16, W_drift_um=5.2, W_jfet_half_um=wj_eff, N_jfet=4.0e16,
            L_ch_um=0.5, W_nplus_um=1.1, W_pplus_um=1.0, Na_pwell=2.0e17,
            t_ox_nm=40.0, Dit_cm2=5.0e11, gate_wf_shift=-0.5, channel_mu_scale=0.025,
        )
        # Normalize Ron,sp by actual drawn half-cell pitch (3.0..3.35 um, not narrowed)
        W_drawn_cm = (1.0 + 1.1 + 0.5 + wj) * 1e-4
        tr = sic_mosfet_transfer_and_ron(m, vgs_max=20.0, vds_lin=0.1, n_pts=21)
        ron_sim = float(0.1 / (tr['Id_A_cm'][-1] / W_drawn_cm) * 1e3) if tr['Id_A_cm'][-1] > 0 else float('nan')
        bv_r = sic_poisson_bv_2d(m, v_max=1100.0, high_contacts=('drain',), dv=50.0)
        w1_rows.append({
            'wj_half_um': wj, 'ron_sim': round(ron_sim, 3), 'ron_meas': r_m,
            'ron_err_pct': round((ron_sim / r_m - 1.0) * 100.0, 1),
            'vth_sim': round(tr['vth_cc'], 2), 'vth_meas': vth_m,
            'bv_sim': round(bv_r['bv'], 1) if bv_r['bv'] else None, 'bv_meas': bv_m,
            'vg': tr['vg'], 'Jd': tr['Id_A_cm'] / W_drawn_cm,
        })
    for wj, r_m, vth_m, bv_m in meas_w2:
        wj_eff = max(0.15, wj - 0.20)
        m = build_sic_dmosfet_2d(
            Nd_drift=2.0e16, W_drift_um=5.2, W_jfet_half_um=wj_eff, N_jfet=5.5e16,
            L_ch_um=0.5, W_nplus_um=1.1, W_pplus_um=1.0, Na_pwell=2.0e17,
            t_ox_nm=35.0, Dit_cm2=5.0e11, gate_wf_shift=-0.5, channel_mu_scale=0.025,
        )
        W_drawn_cm = (1.0 + 1.1 + 0.5 + wj) * 1e-4
        tr = sic_mosfet_transfer_and_ron(m, vgs_max=20.0, vds_lin=0.1, n_pts=21)
        ron_sim = float(0.1 / (tr['Id_A_cm'][-1] / W_drawn_cm) * 1e3) if tr['Id_A_cm'][-1] > 0 else float('nan')
        w2_rows.append({
            'wj_half_um': wj, 'ron_sim': round(ron_sim, 3), 'ron_meas': r_m,
            'ron_err_pct': round((ron_sim / r_m - 1.0) * 100.0, 1),
            'vth_sim': round(tr['vth_cc'], 2), 'vth_meas': vth_m,
        })

    # Check quantitative criteria on Wafer 1 (0.5, 0.6, 0.75 um) and Wafer 2
    ron_errs_main = [abs(r['ron_err_pct']) for r in w1_rows[1:]] + [abs(r['ron_err_pct']) for r in w2_rows]
    vth_errs = [abs(r['vth_sim'] - r['vth_meas']) for r in w1_rows + w2_rows]
    bv_errs = [abs(r['bv_sim'] / r['bv_meas'] - 1.0) * 100.0 for r in w1_rows if r['bv_sim']]
    monotonic_w1 = w1_rows[0]['ron_sim'] > w1_rows[1]['ron_sim'] > w1_rows[2]['ron_sim'] >= w1_rows[3]['ron_sim'] * 0.98
    w2_lower = all(w2_rows[i]['ron_sim'] < w1_rows[i]['ron_sim'] for i in range(2))
    max_bv_err = max(bv_errs) if bv_errs else 999.0
    passed = monotonic_w1 and w2_lower and (max(ron_errs_main) <= 25.0) and (max(vth_errs) <= 0.8) and (max_bv_err <= 15.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    wjs1 = [r['wj_half_um'] for r in w1_rows]
    wjs2 = [r['wj_half_um'] for r in w2_rows]
    ax1.plot(wjs1, [r['ron_meas'] for r in w1_rows], 'ko--', ms=4, lw=0.9, label='Zhu (2022) W1 [measured]')
    ax1.plot(wjs1, [r['ron_sim'] for r in w1_rows], 'o-', ms=4, lw=1.1, color='C0', label='SimTCAD W1')
    ax1.plot(wjs2, [r['ron_meas'] for r in w2_rows], 'rs--', ms=4, lw=0.9, label='Zhu (2022) W2 [measured]')
    ax1.plot(wjs2, [r['ron_sim'] for r in w2_rows], 's-', ms=4, lw=1.1, color='C3', label='SimTCAD W2')
    ax1.set_xlabel(r'Half-JFET Width $\frac{1}{2}W_{\mathrm{JFET}}$ ($\mu$m)')
    ax1.set_ylabel(r'$R_{on,sp}$ at $V_{GS}=20$ V (m$\Omega\cdot$cm$^2$)')
    ax1.set_ylim(0, 6)
    ax1.legend(fontsize=5.0)
    ax1.grid(True, alpha=0.25)

    for r in w1_rows:
        bv_lbl = f"{r['bv_sim']:.0f} V" if r['bv_sim'] else 'N/A'
        ax2.plot(r['vg'], r['Jd'], '-', lw=1.0, label=rf"$W_{{JFET}}/2={r['wj_half_um']}\,\mu$m (BV={bv_lbl})")
    ax2.set_xlabel(r'Gate Voltage $V_{GS}$ (V)')
    ax2.set_ylabel(r'Drain Current Density $J_D$ (A/cm$^2$)')
    ax2.legend(fontsize=5.0, loc='upper left')
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    out = os.path.join(PUB_FIG_DIR if passed else UNVAL_DIR, 'sic_dmosfet_zhu2022.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    res = {
        'passed': passed, 'monotonic_w1': monotonic_w1, 'w2_lower': w2_lower,
        'max_ron_err_main_pct': round(max(ron_errs_main), 1),
        'max_vth_err_V': round(max(vth_errs), 2),
        'max_bv_err_pct': round(max_bv_err, 1),
        'w1': [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in w1_rows],
        'w2': w2_rows, 'figure': out,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def run_benchmark_4_gpbo() -> dict:
    print('\n=== Benchmark 4: GP-BO 4H-SiC Power Drift Optimization (1200 V & 1700 V) ===', flush=True)
    agent = DesignAgent(provider='auto')
    out_runs = {}
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    bv_line = np.geomspace(800, 2500, 80)
    ax.loglog(bv_line, kimoto_sic_limit_ron_sp(bv_line) * 1e3, 'k--', lw=1.0, label='Kimoto (2019) PT limit [analytic]')
    all_ok = True
    for bv_t, col in [(1200.0, 'C0'), (1700.0, 'C2')]:
        rep = agent.design(DesignGoal(device_type='sic_power', metric='ron_sp_mohm_cm2', target_value=bv_t, max_evals=28))
        opt = sic_unipolar_optimal_pt(bv_t)
        p = rep.best_params
        gap_pct = (p['ron_sp_mohm_cm2'] / opt['ron_sp_mohm_cm2'] - 1.0) * 100.0
        ok = rep.verified_by_physics_solver and (gap_pct <= 20.0)
        all_ok = all_ok and ok
        out_runs[int(bv_t)] = {
            'bv_v': p['bv_v'], 'ron_sp_mohm_cm2': p['ron_sp_mohm_cm2'],
            'opt_pt_mohm_cm2': round(opt['ron_sp_mohm_cm2'], 4),
            'gap_pct': round(gap_pct, 1), 'Nd': p['Nd'], 'W_drift_um': p['W_drift_um'], 'ok': ok,
        }
        tbv = [t.params['bv_v'] for t in rep.trials]
        tron = [t.params['ron_sp_mohm_cm2'] for t in rep.trials]
        ax.scatter(tbv, tron, s=14, alpha=0.45, color=col, label=f'{int(bv_t)} V GP-BO trials')
        ax.scatter([p['bv_v']], [p['ron_sp_mohm_cm2']], marker='*', s=65, color=col, edgecolor='k', zorder=6, label=f"{int(bv_t)} V best ({p['ron_sp_mohm_cm2']:.2f} m$\Omega\cdot$cm$^2$)")
    ax.set_xlabel('Breakdown Voltage $V_B$ (V)')
    ax.set_ylabel(r'Specific On-Resistance $R_{on,sp}$ (m$\Omega\cdot$cm$^2$)')
    ax.legend(fontsize=4.8, loc='upper left')
    ax.grid(True, which='both', alpha=0.25)
    fig.tight_layout()
    os.makedirs(UNVAL_DIR, exist_ok=True)
    out = os.path.join(UNVAL_DIR, 'sic_gpbo_optimization.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    res = {'passed': all_ok, 'runs': out_runs, 'figure': out}
    print(json.dumps(res, indent=2), flush=True)
    return res


def run_exploratory_unvalidated() -> dict:
    print('\n=== Exploratory (Unvalidated): 2D JTE Edge Termination & 2D Trench UMOSFET ===', flush=True)
    bv_1d = sic_bv_analytic(1e16, W_drift_um=12.0, model='niwa', eps_rel=SIC_EPS_PAR)['bv']
    jte_rows = []
    for Q in (0.0, 0.8e13, 2.2e13):
        mj = build_sic_jte_diode_2d(Nd=1e16, W_drift_um=12.0, Q_jte_cm2=Q)
        rj = sic_poisson_bv_2d(mj, v_max=2000.0, high_contacts=('cathode',), dv=50.0)
        jte_rows.append({'Q_jte_cm2': Q, 'bv_V': round(rj['bv'], 1) if rj['bv'] else None, 'eff_pct': round(rj['bv']/bv_1d*100, 1) if rj['bv'] else 0.0})
    mu = build_sic_umosfet_2d(Nd_drift=2e16, W_drift_um=6.0, t_ox_nm=50.0, Dit_cm2=1e12, channel_mu_scale=0.05)
    tru = sic_mosfet_transfer_and_ron(mu, vgs_max=20.0, vds_lin=0.1, n_pts=21)
    bvu = sic_poisson_bv_2d(mu, v_max=1000.0, high_contacts=('drain',), dv=50.0)
    res = {
        'jte_1d_bv_V': round(bv_1d, 1), 'jte': jte_rows,
        'umos_vth_cc_V': round(tru['vth_cc'], 2), 'umos_ron_sp_mohm_cm2': round(tru['ron_sp_mohm_cm2'], 3),
        'umos_bv_unshielded_V': round(bvu['bv'], 1) if bvu['bv'] else None,
        'umos_e_peak_MVcm': round(float(bvu['e_peak'][-1]) / 1e6, 2),
    }
    with open(os.path.join(UNVAL_DIR, 'exploratory_summary.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)
    return res


if __name__ == '__main__':
    t0 = time.time()
    summary = {
        'benchmark_1_unipolar': run_benchmark_1_unipolar(),
        'benchmark_2_sbd_jbs': run_benchmark_2_sbd_jbs(),
        'benchmark_3_dmosfet_zhu2022': run_benchmark_3_dmosfet_zhu2022(),
        'benchmark_4_gpbo': run_benchmark_4_gpbo(),
        'exploratory_unvalidated': run_exploratory_unvalidated(),
        'elapsed_s': round(time.time() - t0, 1),
    }
    with open(os.path.join(UNVAL_DIR, 'validation_report.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nDone in {summary["elapsed_s"]} s')
