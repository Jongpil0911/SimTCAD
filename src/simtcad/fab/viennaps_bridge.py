"""External-process (subprocess) bridge to TU Wien ViennaPS / ViennaLS (GPL-3.0).

License boundary
----------------
SimTCAD is licensed under Apache-2.0, whereas ViennaPS / ViennaLS are licensed
under GNU GPL-3.0. To preserve a strict license boundary, SimTCAD NEVER imports
viennaps or viennals in-process and NEVER links against their libraries.
Instead, this module exchanges plain JSON recipe and surface-profile files with
an external subprocess (subprocess.run).

If ViennaPS is not installed in the target environment, detect_viennaps()
reports available=False and run_viennaps_subprocess() skips gracefully
or raises ViennaPSNotAvailableError.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Sequence
import numpy as np

from simtcad.fab.process import ProcessState2D


class ViennaPSNotAvailableError(RuntimeError):
    """Raised when ViennaPS is requested but not installed in the external environment."""


@dataclass(frozen=True)
class ViennaPSInfo:
    """Detection result for an external ViennaPS installation."""

    available: bool
    executable: str
    version: str = ""
    error: str = ""


@dataclass(frozen=True)
class TopographyStep:
    """Single level-set topography step for ViennaPS."""

    kind: str  # isotropic_etch | directional_etch | isotropic_deposit | planarization_cmp
    material: str = "Si"
    rate_um_min: float = 0.1
    time_min: float = 1.0
    sticking_probability: float = 1.0
    params: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid = {"isotropic_etch", "directional_etch", "isotropic_deposit", "planarization_cmp"}
        if self.kind not in valid:
            raise ValueError(f"Unsupported topography step kind {self.kind!r}; expected one of {sorted(valid)}")


@dataclass
class TopographyRecipe:
    """JSON-serializable topography recipe exchanged with the external ViennaPS process."""

    dimension: int = 2
    grid_delta_um: float = 0.01
    x_extent_um: float = 2.0
    y_extent_um: float = 0.0
    trench_width_um: float = 0.5
    trench_depth_um: float = 0.3
    steps: list[TopographyStep] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": int(self.dimension),
            "grid_delta_um": float(self.grid_delta_um),
            "x_extent_um": float(self.x_extent_um),
            "y_extent_um": float(self.y_extent_um),
            "trench_width_um": float(self.trench_width_um),
            "trench_depth_um": float(self.trench_depth_um),
            "steps": [asdict(s) for s in self.steps],
        }


@dataclass
class SurfaceProfile:
    """Surface height profile returned by an external topography run."""

    x_um: np.ndarray
    z_um: np.ndarray
    y_um: np.ndarray | None = None
    material: str = "Si"
    source: str = "viennaps_subprocess"


@dataclass
class ViennaPSResult:
    """Outcome of an external ViennaPS subprocess invocation."""

    ok: bool
    skipped: bool = False
    profile: SurfaceProfile | None = None
    version: str = ""
    stdout: str = ""
    stderr: str = ""
    message: str = ""


_EXTERNAL_RUNNER_SCRIPT = """import json, sys
from pathlib import Path

recipe_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])

try:
    import viennaps as vps
except ImportError as exc:
    out_path.write_text(json.dumps({"ok": False, "missing": True, "error": str(exc)}), encoding="utf-8")
    sys.exit(2)

recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
dim = int(recipe.get("dimension", 2))
vps.setDimension(dim)
domain = vps.Domain(
    gridDelta=float(recipe["grid_delta_um"]),
    xExtent=float(recipe["x_extent_um"]),
    yExtent=float(recipe.get("y_extent_um", 0.0)),
)
vps.MakeTrench(
    domain=domain,
    trenchWidth=float(recipe["trench_width_um"]),
    trenchDepth=float(recipe["trench_depth_um"]),
).apply()

for step in recipe.get("steps", []):
    kind = step["kind"]
    rate = float(step.get("rate_um_min", 0.1))
    t_min = float(step.get("time_min", 1.0))
    if kind == "isotropic_etch":
        model = vps.IsotropicProcess(rate=-abs(rate))
        vps.Process(domain, model, t_min).apply()
    elif kind == "isotropic_deposit":
        model = vps.IsotropicProcess(rate=abs(rate))
        vps.Process(domain, model, t_min).apply()
    elif kind == "directional_etch":
        model = vps.DirectionalProcess(direction=[0.0, -1.0] if dim == 2 else [0.0, 0.0, -1.0], directionalVelocity=abs(rate))
        vps.Process(domain, model, t_min).apply()

mesh = vps.ls.Mesh()
vps.ls.ToSurfaceMesh(domain.getLevelSets()[-1], mesh).apply()
nodes = mesh.nodes
xs = [float(p[0]) for p in nodes]
zs = [float(p[1] if dim == 2 else p[2]) for p in nodes]
ys = [float(p[1]) for p in nodes] if dim == 3 else None

out_path.write_text(
    json.dumps({
        "ok": True,
        "version": str(getattr(vps, "__version__", "unknown")),
        "x_um": xs,
        "z_um": zs,
        "y_um": ys,
    }),
    encoding="utf-8",
)
"""


def detect_viennaps(executable: str | None = None, timeout_s: float = 10.0) -> ViennaPSInfo:
    """Check whether ViennaPS is importable in an external Python process."""
    exe = executable or sys.executable
    try:
        proc = subprocess.run(
            [exe, "-c", "import viennaps as v; print(getattr(v, '__version__', 'unknown'))"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return ViennaPSInfo(available=False, executable=exe, error=str(exc))

    if proc.returncode == 0:
        return ViennaPSInfo(available=True, executable=exe, version=proc.stdout.strip())
    return ViennaPSInfo(available=False, executable=exe, error=(proc.stderr or proc.stdout).strip())


def run_viennaps_subprocess(
    recipe: TopographyRecipe,
    *,
    executable: str | None = None,
    runner_cmd: Sequence[str] | None = None,
    timeout_s: float = 120.0,
    allow_skip: bool = True,
) -> ViennaPSResult:
    """Run a topography recipe in an isolated external subprocess via JSON file exchange."""
    with tempfile.TemporaryDirectory(prefix="simtcad_vps_") as td:
        tmp = Path(td)
        recipe_path = tmp / "recipe.json"
        out_path = tmp / "result.json"
        recipe_path.write_text(json.dumps(recipe.to_dict(), indent=2), encoding="utf-8")

        if runner_cmd is not None:
            cmd = [*list(runner_cmd), str(recipe_path), str(out_path)]
        else:
            script_path = tmp / "run_viennaps.py"
            script_path.write_text(_EXTERNAL_RUNNER_SCRIPT, encoding="utf-8")
            cmd = [executable or sys.executable, str(script_path), str(recipe_path), str(out_path)]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            return ViennaPSResult(ok=False, message=f"ViennaPS subprocess timed out after {timeout_s}s: {exc}")
        except OSError as exc:
            if allow_skip:
                return ViennaPSResult(ok=False, skipped=True, message=f"Executable not available: {exc}")
            raise ViennaPSNotAvailableError(str(exc)) from exc

        if not out_path.is_file():
            msg = (proc.stderr or proc.stdout or f"Subprocess exited with code {proc.returncode}").strip()
            if proc.returncode == 2 and allow_skip:
                return ViennaPSResult(ok=False, skipped=True, stdout=proc.stdout, stderr=proc.stderr, message=msg)
            return ViennaPSResult(ok=False, stdout=proc.stdout, stderr=proc.stderr, message=msg)

        payload = json.loads(out_path.read_text(encoding="utf-8"))
        if payload.get("missing"):
            msg = f"ViennaPS not installed in external environment: {payload.get('error', '')}"
            if allow_skip:
                return ViennaPSResult(ok=False, skipped=True, stdout=proc.stdout, stderr=proc.stderr, message=msg)
            raise ViennaPSNotAvailableError(msg)

        if not payload.get("ok"):
            return ViennaPSResult(
                ok=False,
                stdout=proc.stdout,
                stderr=proc.stderr,
                message=str(payload.get("error", "Unknown external error")),
            )

        xs = np.asarray(payload["x_um"], dtype=float)
        zs = np.asarray(payload["z_um"], dtype=float)
        order = np.argsort(xs)
        ys_raw = payload.get("y_um")
        ys = np.asarray(ys_raw, dtype=float)[order] if ys_raw is not None else None
        prof = SurfaceProfile(
            x_um=xs[order],
            z_um=zs[order],
            y_um=ys,
            material=recipe.steps[-1].material if recipe.steps else "Si",
        )
        return ViennaPSResult(
            ok=True,
            skipped=False,
            profile=prof,
            version=str(payload.get("version", "")),
            stdout=proc.stdout,
            stderr=proc.stderr,
            message="ok",
        )


def apply_surface_to_process_2d(profile: SurfaceProfile, state: ProcessState2D) -> np.ndarray:
    """Interpolate a 2D surface height profile z_surf(x) onto a ProcessState2D grid.

    Returns a boolean mask of shape (nz, nx) that is True for nodes below the
    interpolated surface (z >= z_surf(x)) and False for etched/removed nodes above it.
    """
    z_surf = np.interp(state.x_um, profile.x_um, profile.z_um)
    Z = state.z_um[:, None]
    mask = Z >= z_surf[None, :]
    for sp, arr in state.species_cm3.items():
        state.species_cm3[sp] = np.where(mask, arr, 0.0)
    return mask
