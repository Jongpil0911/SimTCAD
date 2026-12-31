import numpy as np, json, time
import simtcad as ot
from simtcad.design_presets import design_pn_diode, design_mosfet, design_gan_hemt
from simtcad.geom.mesh2d import build_pn_diode_2d, build_mosfet_2d, build_gan_hemt_dmode_2d
from simtcad.device.solver2d import DeviceSolver2D

def relstats(a, b, floor_rel=1e-6):
    a, b = np.asarray(a), np.asarray(b)
    floor = floor_rel * np.abs(b).max()
    m = np.abs(b) > floor
    rel = np.abs(a[m] - b[m]) / np.abs(b[m])
    return dict(max_rel=float(rel.max()), max_abs=float(np.abs(a - b).max()), n_compared=int(m.sum()),
                bitwise_equal=bool(np.array_equal(a, b)))

out = {}
models = dict(mobility="caughey_thomas", srh=True, statistics="boltzmann")
ref = build_pn_diode_2d()
for label, s in [("same_grid", design_pn_diode(grid=(ref.x, ref.y), units="cm")), ("auto_grid", design_pn_diode())]:
    d1 = ot.Device.from_mesh(ref, device_type="pn_diode"); d2 = s.to_device(device_type="pn_diode")
    for d in (d1, d2): d.set_models(**models)
    v = np.linspace(0, 0.7, 15)
    a = d1.sweep("anode", v); b = d2.sweep("anode", v)
    out[f"pn_diode_{label}"] = dict(relstats(b.currents["anode"], a.currents["anode"]), converged=[a.converged, b.converged], mesh=[d2.mesh.nx, d2.mesh.ny])
    if label == "same_grid": vd, id_ref = v, a.currents["anode"]
    out.setdefault("curves", {})[f"diode_{label}"] = b.currents["anode"].tolist()
out["curves"]["diode_preset"] = id_ref.tolist(); out["curves"]["diode_v"] = vd.tolist()

ref = build_mosfet_2d()
for label, s in [("same_grid", design_mosfet(grid=(ref.x, ref.y), units="cm")), ("auto_grid", design_mosfet())]:
    d1 = ot.Device.from_mesh(ref, device_type="mosfet"); d2 = s.to_device(device_type="mosfet")
    for d in (d1, d2): d.set_models(mobility="caughey_thomas", srh=True, auger=True, statistics="fermi")
    v = np.linspace(0, 1.8, 19)
    a = d1.sweep("gate", v, fixed={"drain": 0.05}); b = d2.sweep("gate", v, fixed={"drain": 0.05})
    out[f"mosfet_{label}"] = dict(relstats(b.currents["drain"], a.currents["drain"]), converged=[a.converged, b.converged], mesh=[d2.mesh.nx, d2.mesh.ny])
    out["curves"][f"mos_{label}"] = b.currents["drain"].tolist()
out["curves"]["mos_preset"] = a.currents["drain"].tolist(); out["curves"]["mos_v"] = v.tolist()

ref = build_gan_hemt_dmode_2d()
cfg = ot.gan_hemt().config
v = np.linspace(0, -6, 13)
def run(mesh):
    st = DeviceSolver2D(mesh, config=cfg).sweep_bias("gate", v, fixed_biases={"drain": 0.1}, reset_equilibrium=True)
    return np.array([x.currents["drain"] for x in st]), all(x.converged for x in st)
ip, cp = run(ref)
for label, s in [("same_grid", design_gan_hemt(grid=(ref.x, ref.y), units="cm")), ("auto_grid", design_gan_hemt())]:
    m = s.build()
    i, c = run(m)
    out[f"gan_hemt_{label}"] = dict(relstats(i, ip), converged=[cp, c], mesh=[m.nx, m.ny])
    out["curves"][f"hemt_{label}"] = i.tolist()
out["curves"]["hemt_preset"] = ip.tolist(); out["curves"]["hemt_v"] = v.tolist()
json.dump(out, open("results/design/preset_equivalence.json", "w"), indent=1)
for k, val in out.items():
    if k != "curves": print(k, val)
