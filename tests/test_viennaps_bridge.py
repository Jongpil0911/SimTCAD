"""Tests for ViennaPS/ViennaLS external-process (GPL-3.0 isolated) bridge."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

from simtcad.fab.process import ProcessState2D
from simtcad.fab.viennaps_bridge import (
    TopographyRecipe,
    TopographyStep,
    ViennaPSNotAvailableError,
    apply_surface_to_process_2d,
    detect_viennaps,
    run_viennaps_subprocess,
)


def test_detect_viennaps_graceful() -> None:
    info = detect_viennaps()
    assert isinstance(info.available, bool)
    assert info.executable == sys.executable


def test_missing_viennaps_skips_or_raises() -> None:
    recipe = TopographyRecipe(steps=[TopographyStep("isotropic_etch", rate_um_min=0.05, time_min=2.0)])
    info = detect_viennaps()
    if not info.available:
        res = run_viennaps_subprocess(recipe, allow_skip=True)
        assert not res.ok and res.skipped
        with pytest.raises(ViennaPSNotAvailableError):
            run_viennaps_subprocess(recipe, allow_skip=False)


def test_subprocess_protocol_with_mock_runner(tmp_path: Path) -> None:
    """Verify full JSON recipe -> external subprocess -> surface profile round-trip."""
    mock_script = tmp_path / "mock_vps.py"
    mock_script.write_text(
        """import json, sys, numpy as np
from pathlib import Path
rec = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
xs = np.linspace(0.0, rec["x_extent_um"], 41)
xc = 0.5 * rec["x_extent_um"]
w = rec["trench_width_um"]
depth = rec["trench_depth_um"]
for s in rec["steps"]:
    if s["kind"] == "directional_etch":
        depth += s["rate_um_min"] * s["time_min"]
zs = np.where(np.abs(xs - xc) <= 0.5 * w, depth, 0.0)
out.write_text(json.dumps({"ok": True, "version": "mock-3.0", "x_um": xs.tolist(), "z_um": zs.tolist()}))
""",
        encoding="utf-8",
    )

    recipe = TopographyRecipe(
        dimension=2,
        x_extent_um=2.0,
        trench_width_um=0.6,
        trench_depth_um=0.2,
        steps=[TopographyStep("directional_etch", material="Si", rate_um_min=0.1, time_min=1.5)],
    )
    res = run_viennaps_subprocess(recipe, runner_cmd=[sys.executable, str(mock_script)], allow_skip=False)
    assert res.ok and not res.skipped
    assert res.version == "mock-3.0"
    assert res.profile is not None
    assert len(res.profile.x_um) == 41
    mid = len(res.profile.z_um) // 2
    assert res.profile.z_um[mid] == pytest.approx(0.35)
    assert res.profile.z_um[0] == pytest.approx(0.0)

    x_arr = np.linspace(0.0, 2.0, 41)
    z_arr = np.linspace(0.0, 1.0, 51)
    st = ProcessState2D(x_um=x_arr, z_um=z_arr, species_cm3={"Boron": np.full((51, 41), 1.0e16)})
    mask = apply_surface_to_process_2d(res.profile, st)
    assert mask.shape == (51, 41)
    assert st.species_cm3["Boron"][5, 20] == 0.0
    assert st.species_cm3["Boron"][5, 0] == pytest.approx(1.0e16)


def test_invalid_step_kind_rejected() -> None:
    with pytest.raises(ValueError):
        TopographyStep(kind="unknown_op")


def test_subprocess_timeout_handled(tmp_path: Path) -> None:
    slow_script = tmp_path / "slow.py"
    slow_script.write_text("import time; time.sleep(5)\n", encoding="utf-8")
    recipe = TopographyRecipe()
    res = run_viennaps_subprocess(recipe, runner_cmd=[sys.executable, str(slow_script)], timeout_s=0.2)
    assert not res.ok
    assert "timed out" in res.message.lower()
