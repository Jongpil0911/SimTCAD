
import math, numpy as np
from scipy.special import erfinv
import simtcad as ot
from simtcad.constants import MaterialParams
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_pn_diode_2d
from simtcad.mixedmode import PulseWaveform

# Long-base p+-n diode in constant-current-like RL circuit (V_F, V_R >> V_d; R*Cj << tau)
tau = 2.0e-6  # 2 us -> Lp ~ 49 um, Wn = 220 um (~4.5 Lp)
mesh = build_pn_diode_2d(
    length_um=240.0, height_um=0.5, junction_um=20.0,
    Na=1.0e18, Nd=2.0e16, nx_half=50, ny=3, width_cm=1.0,
)
mat = MaterialParams(tau_n=tau, tau_p=tau)
cfg = SolverConfig(mobility_model="constant", enable_srh=True, enable_auger=False)

r_lim = 20.0e3   # R*Cj ~ 20k * 2pF = 40 ns << 2000 ns
l_ser = 20.0e-6  # L/R = 1 ns << 2000 ns
vf = 6.0         # I_F ~ (6.0 - 0.6)/20k ~ 0.27 mA (J ~ 5.4 A/cm^2, p(0) << Nd=2e16)

for vr in [2.0, 3.5, 6.0, 12.0]:
    t_sw = 50.0e-9
    t_fall = 5.0e-9
    t_end = 2200.0e-9
    ckt = (
        ot.circuit(f"rr_{vr}")
        .add_vsource("V1", "in", "0", PulseWaveform(vf, -vr, td=t_sw, tr=t_fall, tf=t_fall, pw=1e-2))
        .add_resistor("R1", "in", "n_rl", r_lim)
        .add_inductor("L1", "n_rl", "n_a", l_ser)
        .add_device("D1", DeviceSolver2D(mesh, mat=mat, config=cfg), {"anode": "n_a", "cathode": "0"})
    )
    tr = ckt.solve_transient(t_end=t_end, dt=5.0e-9, method="bdf2", adaptive=True, dt_max=15.0e-9)
    t_arr = tr.time
    i_d = tr.device_currents["D1"]["anode"]
    v_d = tr.v("n_a")
    i_f = float(i_d[0])
    post = t_arr >= t_sw
    tp, ip, vp = t_arr[post], i_d[post], v_d[post]
    zc = np.where(ip <= 0.0)[0]
    t_z = float(tp[zc[0]])
    # Use plateau I_R averaged slightly after peak (or at peak)
    i_min_idx = int(np.argmin(ip))
    i_r_pk = float(-ip[i_min_idx])
    b90 = np.where(ip[i_min_idx:] >= -0.90 * i_r_pk)[0]
    t_90 = float(tp[i_min_idx:][b90[0]]) - t_z if len(b90) else float("nan")
    v0 = np.where(vp <= 0.0)[0]
    t_v0 = float(tp[v0[0]]) - t_z if len(v0) else float("nan")
    ratio = i_f / i_r_pk
    t_cc = tau * math.log(1.0 + ratio)
    t_kn = tau * float(erfinv(i_f / (i_f + i_r_pk)) ** 2)
    print(f"Vr={vr:4.1f}V | IF={i_f*1e3:.3f}mA IR={i_r_pk*1e3:.3f}mA (IF/IR={ratio:.2f}) | "
          f"ts(90%)={t_90*1e9:.1f}ns ts(V=0)={t_v0*1e9:.1f}ns | "
          f"Kingston={t_kn*1e9:.1f}ns (err90={100*(t_90-t_kn)/t_kn:+.1f}%, errV0={100*(t_v0-t_kn)/t_kn:+.1f}%) | "
          f"CC={t_cc*1e9:.1f}ns")
