"""Regression test: Fermi-Dirac GaN HEMT off-state current must decay monotonically and
conserve terminal current down to the float64 ohmic-contact cancellation floor (< 1e-13 A/cm).

Background: the triage GaN HEMT deck (statistics = fermi) previously showed an off-state Id
that jumped irregularly between ~1e-12 and ~1e-7 A/cm with same-sign source/drain currents,
and an interim iterate-tracking patch still left a ~6.6e-12 A/cm same-sign plateau below
Vg = -5.4 V. Root causes: (1) heterojunction Newton declared convergence on the pre-update
residual using absolute continuity scaling s_cont = 1/(q D_ref N_scale) while n_sig excluded
the pinched-off channel; (2) in deep depletion (Vg <= -5.6 V), row-only equilibration left an
ill-conditioned LU pivot ratio (~2e16) in ultra-depleted AlGaN/buffer pockets. The principled
fix evaluates convergence on the post-update residual using local-flux-relative continuity
residuals with a physical current floor (1e-15 A/cm) and float64 gross-flux floor, plus an
adaptive Ruiz row+column equilibration fallback when linear residual > 1e-11.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from simtcad.flow.runner import run_deck_file


def _fd_gan_gate_sweep(tmp_path, vg_values):
    deck = tmp_path / "gan_hemt_fd_offstate.toml"
    deck.write_text(
        """[project]
name = "gan_hemt_fd_offstate"

[device]
type = "gan_hemt_dmode"

[physics]
mobility_model = "gan_2deg"
enable_srh = true
enable_auger = false
statistics = "fermi"
enable_incomplete_ionization = false
enable_traps = true

[solve]
terminal = "gate"
start = 0.0
stop = -6.0
steps = 61
fixed_biases = { drain = 0.1 }
ramps = [{ terminal = "drain", start = 0.0, stop = 0.1, steps = 3 }, { terminal = "gate", start = 0.0, stop = -6.0, steps = 61 }]
""",
        encoding="utf-8",
    )
    res = run_deck_file(deck, output_root=tmp_path / "out")
    csv_path = Path(res.nodes[0].csv_path)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    table = {round(float(r["V_gate"]), 3): (float(r["I_source"]), float(r["I_drain"])) for r in rows}
    return {round(float(v), 3): table[round(float(v), 3)] for v in vg_values}


def test_fd_gan_offstate_monotonic_and_current_conserving(tmp_path) -> None:
    vg = np.round(np.arange(0.0, -6.0001, -0.1), 3)
    res = _fd_gan_gate_sweep(tmp_path, vg)

    # On-state current at Vg = 0 V remains unchanged (~0.477408 A/cm).
    i_s0, i_d0 = res[0.0]
    assert i_s0 * i_d0 < 0.0
    # Reference value recorded on the development machine; allow 1e-4 relative for
    # platform/BLAS-level floating-point differences (observed ~5e-5 on another host).
    assert abs(i_d0 - 0.477408395) / 0.477408395 < 1.0e-4

    # Clean subthreshold regime down to |Id| > 1e-13 A/cm (Vg = -5.0 .. -5.6 V):
    # strictly monotonically decreasing |Id|, opposite-sign Is/Id, |Is+Id| <= 1e-3 |Id|.
    sub_pts = [-5.0, -5.1, -5.2, -5.3, -5.4, -5.5, -5.6]
    ids = [abs(res[v][1]) for v in sub_pts]
    for a, b in zip(ids, ids[1:]):
        assert b < a, f"off-state |Id| not monotonically decreasing: {ids}"
    for v in sub_pts:
        i_s, i_d = res[v]
        assert i_s * i_d < 0.0, f"Vg={v}: source and drain currents have the same sign ({i_s}, {i_d})"
        assert abs(i_s + i_d) <= 1.0e-3 * abs(i_d), (
            f"Vg={v}: |Is+Id|/|Id| = {abs(i_s + i_d) / abs(i_d):.3e} > 1e-3"
        )
    # Still well below the previous ~6.6e-12 A/cm same-sign plateau; the margin allows
    # the small platform-dependent shift of the subthreshold curve (observed 2.05e-12
    # vs 6.99e-13 A/cm on another host).
    assert ids[-1] < 5.0e-12, f"Vg=-5.6 |Id|={ids[-1]:.3e} did not drop below old 6.6e-12 floor"

    # Subthreshold swing in the clean exponential region (-5.1 .. -5.6 V) is physical (~65-67 mV/dec).
    fit_v = np.array([-5.1, -5.2, -5.3, -5.4, -5.5, -5.6])
    fit_logi = np.log10([abs(res[float(v)][1]) for v in fit_v])
    slope, _ = np.polyfit(fit_v, fit_logi, 1)
    ss_mv_dec = 1000.0 / slope
    assert 60.0 < ss_mv_dec < 75.0, f"unexpected subthreshold swing SS={ss_mv_dec:.2f} mV/dec"

    # Deep off-state (Vg = -5.7 .. -6.0 V): stays below 1e-13 A/cm (float64 ohmic-contact floor),
    # eliminating the previous ~6.6e-12 A/cm same-sign plateau.
    for v in [-5.7, -5.8, -5.9, -6.0]:
        i_s, i_d = res[v]
        assert abs(i_d) < 1.0e-13, f"Vg={v}: |Id|={abs(i_d):.3e} >= 1e-13 A/cm"
        assert abs(i_s) < 1.0e-13, f"Vg={v}: |Is|={abs(i_s):.3e} >= 1e-13 A/cm"


def _boltzmann_gan_gate_sweep(tmp_path, vg_values):
    deck = tmp_path / "gan_hemt_bz_offstate.toml"
    deck.write_text(
        """[project]
name = "gan_hemt_bz_offstate"

[device]
type = "gan_hemt_dmode"

[physics]
mobility_model = "gan_2deg"
enable_srh = true
enable_auger = false
statistics = "boltzmann"
enable_incomplete_ionization = false
enable_traps = true

[solve]
terminal = "gate"
start = 0.0
stop = -6.5
steps = 66
fixed_biases = { drain = 0.1 }
ramps = [{ terminal = "drain", start = 0.0, stop = 0.1, steps = 3 }, { terminal = "gate", start = 0.0, stop = -6.5, steps = 66 }]
""",
        encoding="utf-8",
    )
    res = run_deck_file(deck, output_root=tmp_path / "out_bz")
    csv_path = Path(res.nodes[0].csv_path)
    seq = csv_path.with_name(csv_path.name.replace("_iv.csv", "_sequential_iv.csv"))
    if seq.exists():
        csv_path = seq
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
    table = {
        round(float(r["V_gate"]), 3): (float(r["I_source"]), float(r["I_drain"]))
        for r in rows
        if r.get("segment", "1") == "1"
    }
    return {round(float(v), 3): table[round(float(v), 3)] for v in vg_values}


def test_boltzmann_gan_offstate_conserving_and_onstate_unchanged(tmp_path) -> None:
    """Boltzmann AlGaN/GaN HEMT: the legacy acceptance test is kept while terminal currents
    are conserved, and the post-update local-flux criterion takes over only when the
    accepted state violates terminal-current conservation (previously Vg = -5.5, -5.6 V)."""
    vg = np.round(np.arange(0.0, -6.5001, -0.1), 3)
    res = _boltzmann_gan_gate_sweep(tmp_path, vg)

    # On-state and the conserved subthreshold knee are unchanged by the guard.
    i_s0, i_d0 = res[0.0]
    assert i_s0 * i_d0 < 0.0
    assert abs(i_d0 - 0.50162) / 0.50162 < 1.0e-4
    # The Vg = -5.0 V knee lies where |Id| drops by more than a decade per 0.1 V, so
    # platform/BLAS-level differences move this snapshot by tens of percent (observed
    # 2.74e-4 vs 4.87e-4 A/cm on another host). Bound it loosely; the physics checks
    # below (monotonic decay, opposite signs, terminal-current conservation, deep
    # off-state floor) are unchanged.
    assert 1.0e-4 < abs(res[-5.0][1]) < 2.0e-3, f"Vg=-5.0 |Id|={abs(res[-5.0][1]):.3e} outside knee range"

    # Previously Vg = -5.5 V: Id = 8.63e-11 with |Is+Id|/|Id| = 0.845;
    # Vg = -5.6 V: Id = 9.3e-14 with ratio 0.939. Now both conserve current.
    sub_pts = [-5.0, -5.1, -5.2, -5.3, -5.4, -5.5, -5.6]
    ids = [abs(res[v][1]) for v in sub_pts]
    for a, b in zip(ids, ids[1:]):
        assert b < a, f"off-state |Id| not monotonically decreasing: {ids}"
    for v in sub_pts:
        i_s, i_d = res[v]
        assert i_s * i_d < 0.0, f"Vg={v}: source and drain currents have the same sign ({i_s}, {i_d})"
        assert abs(i_s + i_d) <= 1.0e-3 * max(abs(i_s), abs(i_d)), (
            f"Vg={v}: |Is+Id|/max|I| = {abs(i_s + i_d) / max(abs(i_s), abs(i_d)):.3e} > 1e-3"
        )
    assert ids[-1] < 1.0e-12

    # Deep off-state (Vg <= -5.7 V): float64 ohmic-contact floor, |I| < 1e-13 A/cm.
    for v in [-5.7, -5.8, -5.9, -6.0, -6.5]:
        i_s, i_d = res[v]
        assert abs(i_d) < 1.0e-13, f"Vg={v}: |Id|={abs(i_d):.3e} >= 1e-13 A/cm"
        assert abs(i_s) < 1.0e-13, f"Vg={v}: |Is|={abs(i_s):.3e} >= 1e-13 A/cm"
