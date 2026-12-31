"""End-to-end 4H-SiC power-device design workflow: structure -> simulate -> optimize.

Run:
    PYTHONPATH=src python examples/sic_power_design.py
"""

from simtcad.ai.design_agent import DesignAgent, DesignGoal
from simtcad.design_presets import design_sic_dmosfet, design_sic_jbs, design_sic_sbd
from simtcad.device.sic import (
    build_sic_dmosfet_2d,
    build_sic_jbs_2d,
    sic_diode_forward_iv,
    sic_mosfet_transfer_and_ron,
    sic_poisson_bv_2d,
    sic_unipolar_optimal_pt,
)


def main() -> None:
    # 1. Optimize a 1200 V 4H-SiC drift layer for minimum Ron,sp via GP-BO
    agent = DesignAgent(provider='auto')
    goal = DesignGoal(device_type='sic_power', metric='ron_sp_mohm_cm2', target_value=1200.0, max_evals=24)
    rep = agent.design(goal)
    opt = sic_unipolar_optimal_pt(1200.0)
    p = rep.best_params
    print(f"[1] GP-BO 1200 V drift: Nd={p['Nd']:.2e} cm^-3, W={p['W_drift_um']:.2f} um -> "
          f"BV={p['bv_v']:.1f} V, Ron,sp={p['ron_sp_mohm_cm2']:.3f} mOhm*cm^2 "
          f"(Kimoto PT opt={opt['ron_sp_mohm_cm2']:.3f} mOhm*cm^2)")

    # 2. Build a 2D JBS diode using the optimized drift layer and simulate forward + reverse
    m_jbs = build_sic_jbs_2d(Nd=p['Nd'], W_drift_um=p['W_drift_um'], Wp_half_um=1.0, Ws_half_um=1.5, barrier_eV=1.19)
    iv_jbs = sic_diode_forward_iv(m_jbs, v_max=2.0, dv=0.1, anode_contacts=('anode_p', 'anode_s'))
    bv_jbs = sic_poisson_bv_2d(m_jbs, v_max=1800.0, high_contacts=('cathode',), dv=100.0)
    print(f"[2] 2D JBS: Von={iv_jbs['v_on_1A_cm2']:.3f} V, Ron,sp={iv_jbs['ron_sp_mohm_cm2']:.3f} mOhm*cm^2, "
          f"2D BV={bv_jbs['bv']:.1f} V")

    # 3. Build a 650 V planar 4H-SiC DMOSFET half-cell and extract Vth, Ron,sp, BV
    m_dmos = build_sic_dmosfet_2d(Nd_drift=2.0e16, W_drift_um=5.2, W_jfet_half_um=0.6, N_jfet=4.0e16, t_ox_nm=40.0, Dit_cm2=5.0e11, channel_mu_scale=0.05)
    tr = sic_mosfet_transfer_and_ron(m_dmos, vgs_max=20.0, vds_lin=0.1, n_pts=21)
    bv_d = sic_poisson_bv_2d(m_dmos, v_max=1100.0, high_contacts=('drain',), dv=50.0)
    print(f"[3] 2D Planar DMOSFET: Vth={tr['vth_cc']:.2f} V, Ron,sp={tr['ron_sp_mohm_cm2']:.3f} mOhm*cm^2, BV={bv_d['bv']:.1f} V")

    # 4. Build the same devices via the declarative Design API presets
    for name, fn in (('SBD', design_sic_sbd), ('JBS', design_sic_jbs), ('DMOSFET', design_sic_dmosfet)):
        m = fn().build()
        print(f'[4] Design preset {name}: mesh {m.nx}x{m.ny}, contacts={list(m.contacts.keys())}')


if __name__ == '__main__':
    main()
