
import math, numpy as np
from scipy.special import erfinv
import simtcad as ot
from simtcad.constants import MaterialParams
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_pn_diode_2d
from simtcad.mixedmode import PulseWaveform

tau = 20.0e-9  # 20 ns -> Lp = sqrt(12 * 20e-9) = 4.9 um << 35 um n-base
mesh = build_pn_diode_2d(
    length_um=40.0, height_um=0.5, junction_um=5.0,
    Na=1.0e18, Nd=5.0e16, nx_half=40, ny=3, width_cm=1.0,
)
mat = MaterialParams(tau_n=tau, tau_p=tau)
cfg = SolverConfig(mobility_model="constant", enable_srh=True, enable_auger=False)

# Low-level injection: V_F = 1.0 V, R = 10 kOhm -> I_F ~ (1.0 - 0.62)/10k ~ 38 uA (J ~ 0.76 A/cm^2, p << Nd=5e16)
# Pure resistive (or tiny L = 100 nH -> L/R = 10 ps << tau) switching to -V_R
r_lim = 10.0e3
l_ser = 100.0e-9  # L/R = 10 ps
vf = 1.05
# I_F ~ 43 uA. Choose V_R so I_R = (V_R + 0.6)/10k gives I_F/I_R ~ 0.3, 0.5, 0.8
# Wait: even simpler, use a CurrentSource PULSE(+I_F, -I_R) in parallel with a 10 MOhm shunt, OR a voltage source with V_R!
# With VoltageSource + R + tiny L, V_R = 0.0 -> I_R ~ 0.62/10k = 62 uA (IF/IR ~ 0.7)
# If we use V_F = 1.8 V, R = 20 kOhm -> I_F ~ 59 uA; V_R = -0.2 (so source goes to +0.2V) -> I_R ~ 21 uA (IF/IR ~ 2.8)!
# Or use an RL circuit with V_F = 2.0 V, R = 20 kOhm -> I_F ~ 69 uA, and V_R in [-0.2, 0.2, 0.8, 2.0] V
for vr_neg in [-0.2, 0.2, 0.8, 2.0]:
    t_sw = 2.0e-9
    t_fall = 0.05e-9
    t_end = 45.0e-9
    ckt = (
        ot.circuit(f"rr_{vr_neg}")
        .add_vsource("V1", "in", "0", PulseWaveform(2.0, -vr_neg, td=t_sw, tr=t_fall, tf=t_fall, pw=1e-6))
        .add_resistor("R1", "in", "n_rl", 20.0e3)
        .add_inductor("L1", "n_rl", "n_a", 100.0e-9)
        .add_device("D1", DeviceSolver2D(mesh, mat=mat, config=cfg), {"anode": "n_a", "cathode": "0"})
    )
    tr = ckt.solve_transient(t_end=t_end, dt=0.25e-9, method="bdf2", adaptive=True, dt_max=0.4e-9)
    t_arr = tr.time
    i_d = tr.device_currents["D1"]["anode"]
    v_d = tr.v("n_a")
    i_f = float(i_d[0])
    # Measure plateau reverse current at t_sw + 0.5 ns
    post = t_arr >= t_sw
    tp, ip, vp = t_arr[post], i_d[post], v_d[post]
    zc = np.where(ip <= 0.0)[0]
    t_z = float(tp[zc[0]])
    i_min_idx = int(np.argmin(ip))
    i_r_pk = float(-ip[i_min_idx])
    # 90% of I_R_pk and V_d = 0 crossing
    b90 = np.where(ip[i_min_idx:] >= -0.90 * i_r_pk)[0]
    t_90 = float(tp[i_min_idx:][b90[0]]) - t_z if len(b90) else float("nan")
    # V_d crossing 0.1 V (or 0 V)
    v0 = np.where(vp <= 0.0)[0]
    t_v0 = float(tp[v0[0]]) - t_z if len(v0) else float("nan")
    ratio = i_f / i_r_pk
    t_cc = tau * math.log(1.0 + ratio)
    t_kn = tau * float(erfinv(i_f / (i_f + i_r_pk)) ** 2)
    print(f"V_rev={-vr_neg:+.1f}V | IF={i_f*1e6:.1f}uA IR={i_r_pk*1e6:.1f}uA (IF/IR={ratio:.2f}) | "
          f"ts(90%)={t_90*1e9:.2f}ns ts(V=0)={t_v0*1e9:.2f}ns | "
          f"Kingston={t_kn*1e9:.2f}ns (err90={100*(t_90-t_kn)/t_kn:+.1f}%) | "
          f"CC={t_cc*1e9:.2f}ns (err90={100*(t_90-t_cc)/t_cc:+.1f}%)")
