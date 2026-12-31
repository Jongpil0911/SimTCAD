
import math, numpy as np
from scipy.special import erfinv
import simtcad as ot
from simtcad.constants import MaterialParams
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_pn_diode_2d
from simtcad.mixedmode import PulseWaveform

# Textbook long-base p+-n diode: tau = 500 ns, Lp ~ 24.5 um, Wn = 110 um (~4.5 Lp), R*Cj ~ 3 ns << tau
tau = 500.0e-9
mesh = build_pn_diode_2d(
    length_um=120.0, height_um=0.5, junction_um=10.0,
    Na=1.0e18, Nd=1.0e16, nx_half=45, ny=3, width_cm=1.0,
)
mat = MaterialParams(tau_n=tau, tau_p=tau)
cfg = SolverConfig(mobility_model="constant", enable_srh=True, enable_auger=False)

r_lim = 2.0e3
l_ser = 1.0e-6  # L/R = 0.5 ns << tau = 500 ns
vf = 1.15  # I_F ~ (1.15 - 0.58)/2k ~ 0.28 mA (J ~ 5.7 A/cm^2 -> low-level injection)

for vr in [0.0, 0.3, 0.8, 2.0]:
    t_sw = 20.0e-9
    t_fall = 2.0e-9
    t_end = 900.0e-9
    ckt = (
        ot.circuit(f"rr_{vr}")
        .add_vsource("V1", "in", "0", PulseWaveform(vf, -vr, td=t_sw, tr=t_fall, tf=t_fall, pw=1e-3))
        .add_resistor("R1", "in", "n_rl", r_lim)
        .add_inductor("L1", "n_rl", "n_a", l_ser)
        .add_device("D1", DeviceSolver2D(mesh, mat=mat, config=cfg), {"anode": "n_a", "cathode": "0"})
    )
    tr = ckt.solve_transient(t_end=t_end, dt=4.0e-9, method="bdf2", adaptive=True, dt_max=8.0e-9)
    t_arr = tr.time
    i_d = tr.device_currents["D1"]["anode"]
    v_d = tr.v("n_a")
    i_f = float(i_d[0])
    post = t_arr >= t_sw
    tp, ip, vp = t_arr[post], i_d[post], v_d[post]
    zc = np.where(ip <= 0.0)[0]
    t_z = float(tp[zc[0]])
    i_min_idx = int(np.argmin(ip))
    i_r_pk = float(-ip[i_min_idx])
    # Plateau current right after switch (average over first 20% of storage)
    b90 = np.where(ip[i_min_idx:] >= -0.90 * i_r_pk)[0]
    t_90 = float(tp[i_min_idx:][b90[0]]) - t_z if len(b90) else float("nan")
    v0 = np.where(vp <= 0.0)[0]
    t_v0 = float(tp[v0[0]]) - t_z if len(v0) else float("nan")
    ratio = i_f / i_r_pk
    t_cc = tau * math.log(1.0 + ratio)
    t_kn = tau * float(erfinv(i_f / (i_f + i_r_pk)) ** 2)
    print(f"Vr={vr:+.1f}V | IF={i_f*1e3:.3f}mA IR={i_r_pk*1e3:.3f}mA (IF/IR={ratio:.2f}) | "
          f"ts(90%)={t_90*1e9:.1f}ns ts(V=0)={t_v0*1e9:.1f}ns | "
          f"Kingston={t_kn*1e9:.1f}ns (err90={100*(t_90-t_kn)/t_kn:+.1f}%, errV0={100*(t_v0-t_kn)/t_kn:+.1f}%) | "
          f"CC={t_cc*1e9:.1f}ns")
