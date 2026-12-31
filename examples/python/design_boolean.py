"""Design example 2: boolean geometry (union / subtract / intersect), gaussian and erf doping."""

from __future__ import annotations

from pathlib import Path
import sys

import simtcad as ot


def main(out_dir: str | Path = "results/design/boolean") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    s = ot.Structure2D("recessed_body", units="um", background="SiO2")
    body = s.rect("body", (0, 0), (3, 1), material="Si", priority=1)
    recess = s.polygon("recess", [(1.2, 0.85), (1.8, 0.85), (1.8, 1.0), (1.2, 1.0)], helper=True)
    body = s.subtract("recessed", body, recess, priority=1)
    pocket = s.circle("pocket", (0.6, 0.5), 0.25, material="Si", priority=2)
    s.dope(body, "boron", 1e16)
    s.dope(pocket, "arsenic", peak=1e19, profile="gaussian", center=(0.6, 0.5), sigma=0.12)
    s.dope((2.0, 0.0, 3.0, 1.0), "phosphorus", profile="erf", peak=1e18, position=2.4, sigma=0.1,
           axis="x", side="+")
    s.contact("left", side="left")
    s.contact("right", side="right")
    s.mesh(max_size=0.05)
    s.refine((1.0, 0.7, 2.0, 1.0), 0.01)

    for what in ("materials", "doping", "mesh"):
        s.plot(what, out / f"boolean_{what}.png")
    print(s.to_script())

    # round trip: the saved file and the generated script rebuild the same structure
    s.save(out / "boolean.ots")
    again = ot.Structure2D.load(out / "boolean.ots")
    assert again.to_script() == s.to_script()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/design/boolean")
