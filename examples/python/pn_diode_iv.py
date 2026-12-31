"""Example 1: 2D Si PN junction diode I-V sweep built purely in Python."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import simtcad as ot


def main(out_dir: str | Path = "results/examples_python/pn_diode") -> dict[str, float]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Build a 2D abrupt PN diode declaratively using Structure
    st = ot.Structure(x_um=np.linspace(0.0, 2.0, 41), y_um=np.linspace(0.0, 0.5, 5))
    st.add_region("si", x=(0.0, 2.0), y=(0.0, 0.5), material="Silicon")
    st.add_doping(x=(0.0, 1.0), y=(0.0, 0.5), Na=1e16)
    st.add_doping(x=(1.0, 2.0), y=(0.0, 0.5), Nd=1e16)
    st.add_contact("anode", side="left")
    st.add_contact("cathode", side="right")

    dev = ot.Device.from_structure(st, device_type="pn_diode")
    dev.set_models(mobility="caughey_thomas", srh=True, statistics="boltzmann")

    # Single bias point check
    pt = dev.solve(bias={"anode": 0.5})
    assert pt.converged

    # Forward I-V sweep
    sweep = dev.sweep("anode", np.linspace(0.0, 0.7, 15))
    assert sweep.converged
    sweep.plot(out / "pn_diode_iv.png", logy=True)
    sweep.to_csv(out / "pn_diode_iv.csv")
    sweep.to_plt(out / "pn_diode_iv.plt")
    sweep.to_vtk(out / "pn_diode_fields.vtu")
    print("PN diode metrics:", sweep.metrics)
    return sweep.metrics


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/examples_python/pn_diode")
