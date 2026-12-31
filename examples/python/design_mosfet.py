"""Design example 1: planar n-MOSFET built entirely with the design API."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

import simtcad as ot
from simtcad.design_presets import design_mosfet


def main(out_dir: str | Path = "results/design/mosfet") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Same geometry as ot.mosfet(), written as explicit design operations
    s = ot.Structure2D("nmos", units="um")
    sub = s.rect("substrate", (0, 0), (2.0, 0.8), material="Si")
    s.rect("gate_oxide", (0, 0.8), (2.0, 0.815), material="SiO2")
    s.dope(sub, "boron", 1e17)
    s.dope((0, 0.65, 0.5, 0.8), "arsenic", 1e19)
    s.dope((1.5, 0.65, 2.0, 0.8), "arsenic", 1e19)
    s.contact("source", at=(0, 0.8, 0.3, 0.8))
    s.contact("drain", at=(1.7, 0.8, 2.0, 0.8))
    s.contact("gate", at=(0.5, 0.815, 1.5, 0.815), kind="gate")
    s.contact("bulk", side="bottom")
    s.mesh(max_size_x=0.05, max_size_y=0.05, y_lines=[0.8 + 0.015 * i / 4 for i in range(5)])
    s.refine((0, 0.65, 2.0, 0.815), 0.005, max_size_x=0.02)

    for what in ("materials", "doping", "mesh"):
        s.plot(what, out / f"nmos_{what}.png")
    s.plot("doping", out / "nmos_doping_abs.png", doping="abs")
    s.to_script(out / "nmos_generated.py")
    s.save(out / "nmos.ots")

    dev = s.to_device(models={"mobility": "caughey_thomas", "srh": True, "auger": True, "statistics": "fermi"},
                      device_type="mosfet")
    sweep = dev.sweep("gate", np.linspace(0.0, 1.8, 19), fixed={"drain": 0.05})
    sweep.plot(out / "nmos_idvg.png", logy=True)
    sweep.to_csv(out / "nmos_idvg.csv")
    print("design MOSFET metrics:", sweep.metrics)
    print("history:")
    print("\n".join(s.history))

    # the preset helper gives the preset grid for exact comparisons
    _ = design_mosfet


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/design/mosfet")
