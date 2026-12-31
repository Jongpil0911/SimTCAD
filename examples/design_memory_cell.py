#!/usr/bin/env python
"""End-to-end non-volatile memory cell design workflow in SimTCAD.

Demonstrates:
  1. Building 2D cell geometries via design_presets (FG NAND & SONOS)
  2. Program / erase / window / retention simulation
  3. Closed-loop GP-BO optimization via DesignAgent to meet 1 ms program time
     and 10-year 85 C data retention
"""
from __future__ import annotations

import numpy as np

from simtcad.ai.design_agent import DesignAgent, DesignGoal
from simtcad.design_presets import design_fg_nand_cell, design_sonos_cell
from simtcad.device import memory as mem


def main() -> None:
    # 1. Structure presets
    s_fg = design_fg_nand_cell(t_tun_nm=8.5)
    s_so = design_sonos_cell(t_tun_nm=3.5, t_nit_nm=6.0, t_blk_nm=7.0)
    print(f"2D Structure presets: {s_fg.name} ({len(s_fg.regions)} regions), {s_so.name} ({len(s_so.regions)} regions)")

    # 2. Floating-gate NAND P/E window & NOR CHE programming
    fg = mem.preset_fg_nand_cell(t_tun_nm=8.5)
    win = fg.program_erase_window(v_pgm=18.0, t_pgm=1e-3, v_ers=18.0, t_ers=5e-3)
    print(f"FG NAND window: Vth_pgm={win['vt_pgm']:.2f} V, Vth_ers={win['vt_ers']:.2f} V, "
          f"MW={win['window_v']:.2f} V, V_read={win['v_read_v']:.2f} V")

    nor = mem.preset_fg_nor_cell()
    tr_che = nor.che_program_transient(vg=9.0, vd=5.0, t_end=1e-4)
    print(f"FG NOR CHE (Vg=9V, Vd=5V, 100 us): Vth {tr_che.vt[0]:.2f} -> {tr_che.vt[-1]:.2f} V")

    # 3. HfO2 FeFET Preisach memory window
    fe = mem.preset_fefet_cell(t_fe_nm=10.0, e_c_mv_cm=1.0)
    mw = fe.memory_window()
    print(f"HfO2 FeFET (10 nm): Vth_L={mw['vth_low_v']:.2f} V, Vth_H={mw['vth_high_v']:.2f} V, MW={mw['mw_v']:.2f} V")

    # 4. Closed-loop DesignAgent optimization (t_tun_nm, V_pgm)
    agent = DesignAgent(provider="offline")
    r_fg = agent.design(DesignGoal.from_natural_language(
        "Design a floating-gate NAND flash cell for 1 ms program time and 10-year retention",
        max_evals=10,
    ))
    print("\n[DesignAgent] FG NAND optimal design:")
    print(f"  params={r_fg.best_params}, t_pgm={r_fg.best_achieved:.3e} s, verified={r_fg.verified_by_physics_solver}")

    r_so = agent.design(DesignGoal.from_natural_language(
        "Design a SONOS charge-trap cell for 1 ms program time and 10-year retention",
        max_evals=10,
    ))
    print("\n[DesignAgent] SONOS optimal design:")
    print(f"  params={r_so.best_params}, t_pgm={r_so.best_achieved:.3e} s, verified={r_so.verified_by_physics_solver}")


if __name__ == "__main__":
    main()
