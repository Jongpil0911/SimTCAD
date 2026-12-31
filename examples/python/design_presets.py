"""Design example 3: PN diode and AlGaN/GaN HEMT presets rebuilt with the design API."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

import simtcad as ot
from simtcad.design_presets import design_gan_hemt, design_pn_diode
from simtcad.device.solver2d import DeviceSolver2D
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d, build_pn_diode_2d


def main(out_dir: str | Path = "results/design/presets") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ref = build_pn_diode_2d()
    s = design_pn_diode(grid=(ref.x, ref.y), units="cm")
    dev = s.to_device(device_type="pn_diode", models=["caughey_thomas", "srh", "boltzmann"])
    sw = dev.sweep("anode", np.linspace(0.0, 0.7, 15))
    sw.plot(out / "design_pn_diode_iv.png", logy=True)
    s.plot("doping", out / "design_pn_diode_doping.png")

    gref = build_gan_hemt_dmode_2d()
    h = design_gan_hemt(grid=(gref.x, gref.y), units="cm")
    h.plot("materials", out / "design_gan_hemt_materials.png")
    cfg = ot.gan_hemt().config
    vg = np.linspace(0.0, -6.0, 13)
    st = DeviceSolver2D(h.build(), config=cfg).sweep_bias("gate", vg, fixed_biases={"drain": 0.1},
                                                          reset_equilibrium=True)
    np.savetxt(out / "design_gan_hemt_idvg.csv",
               np.column_stack([vg, [x.currents["drain"] for x in st]]), delimiter=",",
               header="Vg_V,Id_A_per_cm", comments="")
    h.to_script(out / "design_gan_hemt.py")
    print("done", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/design/presets")
