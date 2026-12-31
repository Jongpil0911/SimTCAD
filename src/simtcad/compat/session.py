"""Thin stateful session wrapper over the public Device / SweepResult scripting API."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from simtcad.api import Device, SolveResult, SweepResult
from simtcad.compat.loader import LoadedDeck
from simtcad.flow.runner import FlowRunResult


class Session:
    """Stateful session used by the CLI REPL and Jupyter notebooks, delegating to api.Device."""

    def __init__(self, output_root: str | Path = "results/interactive") -> None:
        self.output_root = Path(output_root)
        self.device: Device | None = None
        self.last_sweep: SweepResult | None = None

    @property
    def deck(self) -> LoadedDeck | None:
        return self.device.deck if self.device is not None else None

    @property
    def params(self) -> dict[str, Any]:
        return self.device.params if self.device is not None else {}

    @property
    def overrides(self) -> dict[str, Any]:
        return self.device.overrides if self.device is not None else {}

    @property
    def last_run(self) -> FlowRunResult | None:
        return self.last_sweep.flow_run if self.last_sweep is not None else None

    def _require_device(self) -> Device:
        if self.device is None:
            raise RuntimeError("No deck or device loaded. Call load(<path>) first.")
        return self.device

    def _require_result(self) -> SweepResult | SolveResult:
        dev = self._require_device()
        if dev.last_result is None:
            raise RuntimeError("No simulation result yet. Call solve() or sweep(...) first.")
        return dev.last_result

    def load(self, path: str | Path, params: Mapping[str, Any] | None = None) -> LoadedDeck:
        """Load any supported deck via api.load()."""
        from simtcad.api import load as api_load
        self.device = api_load(path, params=params, output_root=self.output_root)
        self.last_sweep = None
        assert self.device.deck is not None
        return self.device.deck

    def attach(self, device: Device) -> Device:
        """Attach a pure-Python api.Device to this interactive session."""
        self.device = device
        from simtcad.api import SweepResult
        self.last_sweep = device.last_result if isinstance(device.last_result, SweepResult) else None
        return device

    def set(self, key: str, value: Any) -> Any:
        return self._require_device().set(key, value)

    def vars(self) -> dict[str, Any]:
        return self._require_device().vars() if self.device is not None else {"params": {}, "overrides": {}}

    def info(self) -> dict[str, Any]:
        return self.device.info() if self.device is not None else {"loaded": False}

    def solve(self) -> FlowRunResult:
        dev = self._require_device()
        res = dev.solve(output_root=self.output_root)
        from simtcad.api import SweepResult
        if isinstance(res, SweepResult):
            self.last_sweep = res
            if res.flow_run is not None:
                return res.flow_run
        raise RuntimeError("solve() produced an in-memory SolveResult without a FlowRunResult")

    def sweep(self, terminal: str, start: float, stop: float, steps: int = 21) -> FlowRunResult:
        dev = self._require_device()
        sw = dev.sweep(terminal, start, stop, steps=steps, output_root=self.output_root)
        self.last_sweep = sw
        assert sw.flow_run is not None
        return sw.flow_run

    def plot(
        self,
        kind: str = "iv",
        out: str | Path | None = None,
        logy: bool = False,
        backend: str = "auto",
    ) -> tuple[Path, Any]:
        res = self._require_result()
        from simtcad.api import SolveResult
        if isinstance(res, SolveResult):
            fname = kind.split(":", 1)[1].strip() if kind.startswith("field:") else "psi"
            return res.plot(field=fname, out=out, backend=backend)
        if kind.startswith("field:"):
            fname = kind.split(":", 1)[1].strip() or "psi"
            return res.plot_field(field=fname, out=out, backend=backend)
        return res.plot(out=out, logy=logy, backend=backend)

    def export(self, out_path: str | Path, fmt: str | None = None) -> Path:
        res = self._require_result()
        dest = Path(out_path)
        kind = (fmt or dest.suffix.lstrip(".")).lower()
        from simtcad.api import SolveResult
        if isinstance(res, SolveResult):
            if kind in ("vtu", "vtk"):
                return res.to_vtk(dest)
            raise ValueError("Single-bias SolveResult only supports VTK/VTU field export")
        if kind == "csv":
            return res.to_csv(dest)
        if kind == "plt":
            return res.to_plt(dest)
        if kind in ("vtu", "vtk"):
            return res.to_vtk(dest)
        raise ValueError(f"Unsupported export format: {kind!r} (expected csv, plt, vtu, or vtk)")

    def measurement_files(self) -> list[Path]:
        from simtcad.measurements import discover_measurements
        deck = self.device.deck.source_path if self.device is not None and self.device.deck is not None else None
        return discover_measurements(deck=deck)

    def load_measurement(self, path: str | Path | None = None, **kwargs: Any) -> Any:
        from simtcad.measurements import load_measurement, locate_measurement
        if path is None:
            files = self.measurement_files()
            if not files:
                raise FileNotFoundError("No measurement files found in measurements/")
            if len(files) > 1:
                raise ValueError(f"Several measurement files found; choose one: {[str(f) for f in files]}")
            p = files[0]
        else:
            deck = self.device.deck.source_path if self.device is not None and self.device.deck is not None else None
            p = locate_measurement(path, deck=deck)
        m = load_measurement(p, **kwargs)
        self.measurement = m
        return m

    def _measurement(self, path: str | Path | None = None) -> Any:
        if path is not None:
            return self.load_measurement(path)
        m = getattr(self, "measurement", None)
        if m is not None:
            return m
        return self.load_measurement(None)

    def compare(self, path: str | Path | None = None, **kwargs: Any) -> Any:
        from simtcad.api import SweepResult, compare
        res = self.last_sweep
        dev = self._require_device()
        if isinstance(dev.last_result, SweepResult):
            res = dev.last_result
        if res is None:
            raise RuntimeError("No sweep result yet. Run solve or sweep first.")
        m = self._measurement(path)
        self.comparison = compare(res, m, **kwargs)
        return self.comparison

    def calibrate(self, parameters: Mapping[str, Any], **kwargs: Any) -> Any:
        from simtcad.calibration import calibrate
        dev = self._require_device()
        result = calibrate(dev, self._measurement(), parameters, **kwargs)
        self.last_sweep = dev.last_result  # type: ignore[assignment]
        self.comparison = result.comparison
        return result
