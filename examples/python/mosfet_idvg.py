"""Example 2: 2D planar Si n-MOSFET Id-Vg transfer sweep built purely in Python."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import simtcad as ot


def main(out_dir: str | Path = "results/examples_python/mosfet_idvg") -> dict[str, float]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    dev = ot.mosfet(L_gate_um=1.0, t_ox_nm=15.0, Na_sub=1e17, Nd_sd=1e19)
    dev.set_models(mobility="caughey_thomas", srh=True, auger=True, statistics="fermi")

    sweep = dev.sweep("gate", np.linspace(0.0, 1.8, 13), fixed={"drain": 0.05})
    assert sweep.converged
    sweep.plot(out / "mosfet_idvg.png", logy=True)
    sweep.to_csv(out / "mosfet_idvg.csv")
    sweep.to_plt(out / "mosfet_idvg.plt")
    sweep.to_vtk(out / "mosfet_fields.vtu")
    print("MOSFET metrics:", sweep.metrics)
    return sweep.metrics


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/examples_python/mosfet_idvg")
