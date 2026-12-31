"""Off-state electrostatic run for one field-plate geometry. Usage: run_case.py LFP tpass [mesh_scale] [vdmax]"""
import sys, time, json
import numpy as np
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d
from simtcad.geom import fieldplate as F
from simtcad.geom.fieldplate import GeometrySpec, PassivationSpec, FieldPlateSpec

LFP = float(sys.argv[1]); TP = float(sys.argv[2])
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
vdmax = float(sys.argv[4]) if len(sys.argv) > 4 else 40.0
tag = sys.argv[5] if len(sys.argv) > 5 else f"L{LFP:g}_t{TP:g}_s{scale:g}"
VG = -7.0
LGD = 4.0

base = build_gan_hemt_dmode_2d(L_gd_um=LGD)
if TP <= 0:
    mesh, info = base, {}
else:
    fps = [] if LFP <= 0 else [FieldPlateSpec("gfp", "gate", LFP, TP, 100.0)]
    mesh, info = F.apply_gan_geometry(base, GeometrySpec(passivations=[PassivationSpec("SiN", TP)], field_plates=fps, mesh_scale=scale))
s = F.make_solver(mesh)
t0 = time.time()
s.solve_equilibrium()
rg = s.sweep_bias("gate", list(np.arange(-0.5, VG - 1e-9, -0.5)), fixed_biases={"drain": 0.1})
assert rg[-1].converged, "gate sweep failed"
out = {"x": mesh.x, "y": mesh.y, "y_surf": base.y[-1]}
prev = 0.1
reached = []
for vd in [1, 2, 5, 10, 15, 20, 30, 40, 50, 60]:
    if vd > vdmax:
        break
    if time.time() - t0 > 240:
        print("time budget exceeded", flush=True); break
    r = s._solve_bias_adaptive("drain", prev, vd, {"gate": VG, "drain": 0.0})
    print(tag, "Vd", vd, r.converged, r.iterations, r.ptc_used, "%.3e" % r.currents["drain"], "%.3e" % r.currents["source"], round(time.time() - t0, 1), flush=True)
    if not r.converged:
        break
    prev = vd
    reached.append(vd)
    out[f"psi_{vd:g}"] = r.psi
    out[f"n_{vd:g}"] = r.n
    out["reached"] = np.array(reached)
    out["info"] = json.dumps(info)
    np.savez_compressed(f"results/fieldplate/raw/{tag}.npz", **out)
out["reached"] = np.array(reached)
out["info"] = json.dumps(info)
np.savez_compressed(f"results/fieldplate/raw/{tag}.npz", **out)
print("DONE", tag, reached, mesh.nx, mesh.ny, round(time.time() - t0, 1), flush=True)
