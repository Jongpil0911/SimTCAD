"""Example 3: Load an existing TCAD .cmd deck and modify parameters in Python."""

from __future__ import annotations

from pathlib import Path
import sys
import simtcad as ot


def main(out_dir: str | Path = "results/examples_python/modify_deck") -> dict[str, float]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[2]
    deck_path = repo_root / "tests" / "fixtures" / "triage" / "si_diode" / "Diode_des.cmd"

    # Load existing TCAD deck (sibling gtree.dat and sde_dvs.cmd are resolved automatically)
    dev = ot.load(deck_path, output_root=out)
    dev.set("Va", 0.65)
    dev.set("device.Na", 2e16)
    dev.set_models(statistics="fermi")

    sweep = dev.solve()
    assert sweep.converged
    sweep.plot(out / "modified_diode_iv.png", logy=True)
    sweep.to_csv(out / "modified_diode_iv.csv")
    sweep.to_plt(out / "modified_diode_iv.plt")
    sweep.to_vtk(out / "modified_diode_fields.vtu")
    print("Modified deck metrics:", sweep.metrics)
    return sweep.metrics


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/examples_python/modify_deck")
