"""Public Python scripting API for semiconductor TCAD simulations.

Designed so users can write plain Python scripts or Jupyter notebooks using the
exact same objects that power the interactive REPL:

    import numpy as np
    import simtcad as ot

    # 1) Build purely in Python
    dev = ot.mosfet(L_gate_um=1.0, t_ox_nm=15.0, Na_sub=1e17)
    dev.set_models(mobility="caughey_thomas", srh=True, statistics="fermi")
    sweep = dev.sweep("gate", np.linspace(0.0, 2.0, 21), fixed={"drain": 0.05})
    sweep.plot("mosfet_idvg.png", logy=True)
    sweep.to_csv("mosfet_idvg.csv")

    # 2) Or load an existing TCAD deck and tweak parameters
    dev = ot.load("tests/fixtures/triage/si_diode/Diode_des.cmd")
    dev.set("Va", 0.75)
    sweep = dev.solve()
    sweep.to_plt("diode.plt")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tempfile
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np

from simtcad.compat.exporters import (
    export_csv,
    export_iv_plt_from_csv,
    export_plt,
    export_vtk,
)
from simtcad.compat.loader import LoadedDeck, load_deck, run_compatible_deck
from simtcad.constants import MaterialParams
from simtcad.device.analytic import (
    extract_diode_ideality,
    extract_hemt_metrics,
    extract_mosfet_metrics,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig, SolverResult
from simtcad.flow.runner import FlowNodeResult, FlowRunResult, FlowRunner
from simtcad.geom.mesh2d import (
    Contact,
    Mesh2D,
    RegionType,
    build_gan_hemt_dmode_2d,
    build_gan_hemt_pgate_2d,
    build_mosfet_2d,
    build_pmos_2d,
    build_pn_diode_2d,
)
from simtcad.materials import (
    Material,
    algan_material,
    gan_material,
    silicon_material,
    sio2_material,
)
from simtcad.triage.convert import _emit_toml


def _coerce_scalar(val: Any) -> Any:
    if not isinstance(val, str):
        return val
    s = val.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if "." in s or "e" in low:
            return float(s)
        return int(s)
    except ValueError:
        return s


def _resolve_material(name: str | Material) -> tuple[RegionType, Material]:
    if isinstance(name, Material):
        rt = RegionType.OXIDE if name.is_insulator else RegionType.SILICON
        return rt, name
    low = name.strip().lower()
    if low in ("silicon", "si"):
        return RegionType.SILICON, silicon_material()
    if low in ("oxide", "sio2"):
        return RegionType.OXIDE, sio2_material()
    if low == "gan":
        return RegionType.GAN, gan_material()
    if low.startswith("algan"):
        return RegionType.ALGAN, algan_material(0.25)
    raise ValueError(f"Unsupported material {name!r} (expected Silicon, SiO2/Oxide, GaN, or AlGaN)")


# --------------------------------------------------------------------------- #
# Pure-Python 2D Structure Builder
# --------------------------------------------------------------------------- #

class Structure:
    """Declarative 2D device structure builder (mesh, regions, materials, doping, contacts).

    Coordinates are given in micrometers [um]; concentrations in [cm^-3].
    """

    def __init__(
        self,
        x_um: Sequence[float] | np.ndarray,
        y_um: Sequence[float] | np.ndarray,
        width_cm: float = 1.0,
    ) -> None:
        self.x = np.asarray(x_um, dtype=np.float64) * 1e-4
        self.y = np.asarray(y_um, dtype=np.float64) * 1e-4
        if self.x.ndim != 1 or self.y.ndim != 1 or self.x.size < 2 or self.y.size < 2:
            raise ValueError("x_um and y_um must be 1D coordinate arrays with at least 2 points")
        self.width_cm = float(width_cm)
        self._regions: list[tuple[tuple[float, float], tuple[float, float], str | Material]] = []
        self._dopings: list[tuple[tuple[float, float], tuple[float, float], float, float]] = []
        self._contacts: list[dict[str, Any]] = []

    def add_region(
        self,
        name: str,
        x: tuple[float, float],
        y: tuple[float, float],
        material: str | Material = "Silicon",
    ) -> "Structure":
        """Add a rectangular material region (coordinates in um)."""
        _ = name
        self._regions.append(((float(x[0]), float(x[1])), (float(y[0]), float(y[1])), material))
        return self

    def add_doping(
        self,
        x: tuple[float, float],
        y: tuple[float, float],
        Na: float = 0.0,
        Nd: float = 0.0,
    ) -> "Structure":
        """Set uniform acceptor (Na) and/or donor (Nd) doping [cm^-3] in a box (um)."""
        self._dopings.append(((float(x[0]), float(x[1])), (float(y[0]), float(y[1])), float(Na), float(Nd)))
        return self

    def add_contact(
        self,
        name: str,
        side: str = "left",
        x: tuple[float, float] | None = None,
        y: tuple[float, float] | None = None,
        kind: str = "ohmic",
        workfunction_shift: float = 0.0,
        workfunction_eV: float | None = None,
    ) -> "Structure":
        """Add a boundary contact on left/right/top/bottom (optional x or y span in um)."""
        self._contacts.append({
            "name": name,
            "side": side.lower(),
            "x": x,
            "y": y,
            "kind": kind,
            "workfunction_shift": float(workfunction_shift),
            "workfunction_eV": float(workfunction_eV) if workfunction_eV is not None else None,
        })
        return self

    def build(self) -> Mesh2D:
        """Compile the declarative structure into a Mesh2D for the 2D device solver."""
        nx, ny = self.x.size, self.y.size
        cell_region = np.full((ny - 1, nx - 1), int(RegionType.SILICON), dtype=np.int32)
        xc_um = 0.5 * (self.x[:-1] + self.x[1:]) * 1e4
        yc_um = 0.5 * (self.y[:-1] + self.y[1:]) * 1e4
        XC, YC = np.meshgrid(xc_um, yc_um)

        materials: dict[int, Material] = {int(RegionType.SILICON): silicon_material()}
        for (x0, x1), (y0, y1), mat_spec in self._regions:
            rt, mat = _resolve_material(mat_spec)
            mask = (XC >= x0 - 1e-9) & (XC <= x1 + 1e-9) & (YC >= y0 - 1e-9) & (YC <= y1 + 1e-9)
            cell_region[mask] = int(rt)
            materials[int(rt)] = mat

        x_um = self.x * 1e4
        y_um = self.y * 1e4
        XN, YN = np.meshgrid(x_um, y_um)
        Na = np.zeros((ny, nx), dtype=np.float64)
        Nd = np.zeros((ny, nx), dtype=np.float64)
        for (x0, x1), (y0, y1), na_v, nd_v in self._dopings:
            mask = (XN >= x0 - 1e-9) & (XN <= x1 + 1e-9) & (YN >= y0 - 1e-9) & (YN <= y1 + 1e-9)
            if na_v > 0:
                Na[mask] = na_v
            if nd_v > 0:
                Nd[mask] = nd_v

        contacts: dict[str, Contact] = {}
        for c in self._contacts:
            side = c["side"]
            if side == "left":
                iy = np.arange(ny)
                if c["y"] is not None:
                    iy = iy[(y_um >= c["y"][0] - 1e-9) & (y_um <= c["y"][1] + 1e-9)]
                idx = iy * nx + 0
            elif side == "right":
                iy = np.arange(ny)
                if c["y"] is not None:
                    iy = iy[(y_um >= c["y"][0] - 1e-9) & (y_um <= c["y"][1] + 1e-9)]
                idx = iy * nx + (nx - 1)
            elif side == "bottom":
                ix = np.arange(nx)
                if c["x"] is not None:
                    ix = ix[(x_um >= c["x"][0] - 1e-9) & (x_um <= c["x"][1] + 1e-9)]
                idx = 0 * nx + ix
            elif side == "top":
                ix = np.arange(nx)
                if c["x"] is not None:
                    ix = ix[(x_um >= c["x"][0] - 1e-9) & (x_um <= c["x"][1] + 1e-9)]
                idx = (ny - 1) * nx + ix
            else:
                raise ValueError(f"Unknown contact side {side!r} (expected left, right, top, or bottom)")
            contacts[c["name"]] = Contact(
                name=c["name"],
                node_indices=idx.astype(np.int64),
                kind=c["kind"],
                workfunction_shift=c["workfunction_shift"],
                workfunction_eV=c["workfunction_eV"],
            )

        return Mesh2D(
            x=self.x,
            y=self.y,
            cell_region=cell_region,
            net_doping=Nd - Na,
            total_doping=Nd + Na,
            contacts=contacts,
            width=self.width_cm,
            region_materials=materials if len(materials) > 1 or int(RegionType.SILICON) not in materials else {},
            Nd=Nd,
            Na=Na,
        )


# --------------------------------------------------------------------------- #
# Public Result Objects: SolveResult and SweepResult
# --------------------------------------------------------------------------- #

def _plot_field_array(
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    val: np.ndarray,
    field_name: str,
    out_path: Path,
    use_plotly: bool,
) -> tuple[Path, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2] if arr.shape[1:] == (len(y_cm), len(x_cm)) else arr[:, :, arr.shape[2] // 2]
    z2d = arr if arr.shape == (len(y_cm), len(x_cm)) else arr.T
    if use_plotly:
        import plotly.graph_objects as go
        fig = go.Figure(data=go.Heatmap(x=x_cm * 1e4, y=y_cm * 1e4, z=z2d))
        fig.update_layout(title=f"Field: {field_name}", xaxis_title="x [um]", yaxis_title="y [um]")
        fig.write_html(str(out_path), include_plotlyjs="cdn")
        return out_path, fig

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simtcad.viz.plotter import apply_ieee_style

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    im = ax.pcolormesh(x_cm * 1e4, y_cm * 1e4, z2d, shading="auto")
    fig.colorbar(im, ax=ax, label=field_name)
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_title(f"Field: {field_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path, fig


@dataclass
class SolveResult:
    """Single bias-point device solution."""

    raw: SolverResult
    calibration: dict[str, Any] | None = None

    @property
    def biases(self) -> dict[str, float]:
        return dict(self.raw.biases)

    @property
    def currents(self) -> dict[str, float]:
        return dict(self.raw.currents)

    @property
    def converged(self) -> bool:
        return bool(self.raw.converged)

    @property
    def iterations(self) -> int:
        return int(self.raw.iterations)

    @property
    def residual_norm(self) -> float:
        return float(self.raw.residual_norm)

    @property
    def psi(self) -> np.ndarray:
        return self.raw.psi

    @property
    def n(self) -> np.ndarray:
        return self.raw.n

    @property
    def p(self) -> np.ndarray:
        return self.raw.p

    @property
    def Ec(self) -> np.ndarray | None:
        return self.raw.Ec

    @property
    def Ev(self) -> np.ndarray | None:
        return self.raw.Ev

    @property
    def x(self) -> np.ndarray:
        return self.raw.mesh.x

    @property
    def y(self) -> np.ndarray:
        return self.raw.mesh.y

    def fields_dict(self) -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {
            "x": self.raw.mesh.x,
            "y": self.raw.mesh.y,
            "psi": self.raw.psi,
            "n": self.raw.n,
            "p": self.raw.p,
            "net_doping": self.raw.mesh.net_doping,
        }
        if self.raw.Ec is not None:
            d["Ec"] = self.raw.Ec
        if self.raw.Ev is not None:
            d["Ev"] = self.raw.Ev
        return d

    def plot(
        self,
        field: str = "psi",
        out: str | Path | None = None,
        backend: str = "auto",
    ) -> tuple[Path, Any]:
        """Plot a 2D field snapshot to IEEE 300 DPI PNG or Plotly HTML."""
        fdict = self.fields_dict()
        if field not in fdict:
            raise KeyError(f"Unknown field {field!r}. Available: {sorted(fdict.keys())}")
        use_plotly = backend == "plotly" or (out is not None and str(out).lower().endswith(".html"))
        ext = ".html" if use_plotly else ".png"
        dest = Path(out) if out is not None else Path(f"field_{field}{ext}")
        return _plot_field_array(self.x, self.y, fdict[field], field, dest, use_plotly)

    def to_vtk(
        self,
        path: str | Path,
        *,
        rich: bool = True,
        length_unit: str = "um",
        extrude_um: float | None = None,
        extrude_layers: int = 1,
    ) -> Path:
        """Export fields to VTK XML for ParaView.

        By default (.vtu / .vts) writes the full field set of
        simtcad.io.vtk_export: psi, n, p, log10(n), log10(p), E vector,
        |E|, net doping, signed-log doping, region and contact ids, and
        quasi-Fermi potentials. Legacy ASCII .vtk keeps the original writer.
        rich=False selects the original minimal .vtu writer.
        """
        if rich and Path(path).suffix.lower() in (".vtu", ".vts"):
            from simtcad.io.vtk_export import export_vtk as export_vtk_rich

            return export_vtk_rich(self.raw, path, length_unit=length_unit,
                                   extrude_um=extrude_um, extrude_layers=extrude_layers)
        return export_vtk(path, self.fields_dict())


@dataclass
class SweepResult:
    """Bias-sweep simulation result with plotting and CSV/PLT/VTK export helpers."""

    terminal: str
    voltages: np.ndarray
    currents: dict[str, np.ndarray]
    fixed_biases: dict[str, float] = field(default_factory=dict)
    converged: bool = True
    metrics: dict[str, float] = field(default_factory=dict)
    device_type: str = "device"
    states: list[SolveResult] = field(default_factory=list, repr=False)
    csv_path: Path | None = None
    fields_path: Path | None = None
    output_dir: Path | None = None
    flow_run: FlowRunResult | None = field(default=None, repr=False)
    calibration: dict[str, Any] | None = None

    @property
    def last_state(self) -> SolveResult | None:
        return self.states[-1] if self.states else None

    def current(self, name: str | None = None) -> np.ndarray:
        """Return the 1D current array for the named terminal (or primary output terminal)."""
        if name is not None:
            return self.currents[name]
        for pref in ("drain", "anode"):
            if pref in self.currents:
                return self.currents[pref]
        return next(iter(self.currents.values()))

    def _primary_current_name(self, name: str | None = None) -> str:
        if name is not None:
            return name
        for pref in ("drain", "anode"):
            if pref in self.currents:
                return pref
        return next(iter(self.currents.keys()), "")

    def plot(
        self,
        out: str | Path | None = None,
        logy: bool = False,
        current: str | None = None,
        backend: str = "auto",
    ) -> tuple[Path, Any]:
        """Plot the I-V sweep to IEEE 300 DPI PNG or interactive Plotly HTML."""
        use_plotly = backend == "plotly" or (out is not None and str(out).lower().endswith(".html"))
        ext = ".html" if use_plotly else ".png"
        if out is None:
            base = self.output_dir or Path(".")
            out_path = base / f"{self.device_type}_iv{ext}"
        else:
            out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        x = np.asarray(self.voltages, dtype=np.float64)
        cur_name = self._primary_current_name(current)
        y = np.asarray(self.currents[cur_name], dtype=np.float64) if cur_name else np.zeros_like(x)
        y_plot = np.maximum(np.abs(y), 1e-30) if logy else y

        if use_plotly:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=y_plot, mode="lines+markers", name=f"I_{cur_name}"))
            fig.update_layout(
                title=f"{self.device_type}: I({cur_name}) vs V({self.terminal})" + (" (calibrated)" if self.calibration else ""),
                xaxis_title=f"V_{self.terminal} [V]",
                yaxis_title=f"|I_{cur_name}| [A/cm]" if logy else f"I_{cur_name} [A/cm]",
                yaxis_type="log" if logy else "linear",
                template="plotly_white",
            )
            fig.write_html(str(out_path), include_plotlyjs="cdn")
            return out_path, fig

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from simtcad.viz.plotter import apply_ieee_style

        apply_ieee_style()
        fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
        if logy:
            ax.semilogy(x, y_plot, "-", linewidth=1.2)
            ax.set_ylabel(f"|I_{cur_name}| (A/cm)")
        else:
            ax.plot(x, y_plot, "-", linewidth=1.2)
            ax.set_ylabel(f"I_{cur_name} (A/cm)")
        ax.set_xlabel(f"V_{self.terminal} (V)")
        ax.set_title(f"{self.device_type} IV" + (" (calibrated)" if self.calibration else ""))
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return out_path, fig

    def plot_field(
        self,
        field: str = "psi",
        out: str | Path | None = None,
        backend: str = "auto",
    ) -> tuple[Path, Any]:
        """Plot a 2D field snapshot from the last bias point."""
        use_plotly = backend == "plotly" or (out is not None and str(out).lower().endswith(".html"))
        ext = ".html" if use_plotly else ".png"
        if out is None:
            base = self.output_dir or Path(".")
            out_path = base / f"{self.device_type}_field_{field}{ext}"
        else:
            out_path = Path(out)
        if self.last_state is not None:
            return self.last_state.plot(field=field, out=out_path, backend=backend)
        if self.fields_path is not None and self.fields_path.is_file():
            with np.load(self.fields_path, allow_pickle=False) as npz:
                if field not in npz.files:
                    raise KeyError(f"Field {field!r} not found. Available: {npz.files}")
                return _plot_field_array(npz["x"], npz["y"], npz[field], field, out_path, use_plotly)
        raise RuntimeError("No 2D/3D field snapshot available for this sweep.")

    def to_csv(self, path: str | Path) -> Path:
        """Export the I-V sweep to a standard CSV file."""
        cols: dict[str, Any] = {f"V_{self.terminal}": self.voltages}
        for k, v in self.currents.items():
            cols[f"I_{k}"] = v
        out = export_csv(path, cols)
        self._calibration_sidecar(out)
        return out

    def _calibration_sidecar(self, out: Path) -> None:
        if self.calibration:
            import json
            Path(str(out) + ".calibration.json").write_text(
                json.dumps(self.calibration, indent=2, default=str), encoding="utf-8")

    def to_plt(self, path: str | Path) -> Path:
        """Export the I-V sweep to plain-text DF-ISE .plt curve format."""
        out = self._to_plt(path)
        self._calibration_sidecar(out)
        return out

    def _to_plt(self, path: str | Path) -> Path:
        if self.csv_path is not None and self.csv_path.is_file():
            return export_iv_plt_from_csv(self.csv_path, path, fixed_biases=self.fixed_biases or None)
        datasets: dict[str, Any] = {f"{self.terminal} OuterVoltage": self.voltages}
        for k, v in self.currents.items():
            datasets[f"{k} TotalCurrent"] = v
        for k, val in self.fixed_biases.items():
            if k != self.terminal and f"{k} OuterVoltage" not in datasets:
                datasets[f"{k} OuterVoltage"] = np.full(len(self.voltages), float(val), dtype=np.float64)
        return export_plt(path, datasets)

    def to_vtk(self, path: str | Path, **kwargs: Any) -> Path:
        """Export the last bias point's 2D/3D fields to VTK XML (.vtu/.vts) or legacy (.vtk)."""
        if self.last_state is not None:
            out = self.last_state.to_vtk(path, **kwargs)
            self._calibration_sidecar(out)
            return out
        if self.fields_path is not None and self.fields_path.is_file():
            out = export_vtk(path, self.fields_path)
            self._calibration_sidecar(out)
            return out
        raise RuntimeError("No field snapshot available to export to VTK/VTU.")


def _sweep_from_flow(run: FlowRunResult, fixed_biases: Mapping[str, float] | None = None) -> SweepResult:
    node: FlowNodeResult = run.nodes[0]
    return SweepResult(
        terminal=node.bias_terminal,
        voltages=np.asarray(node.bias_values, dtype=np.float64),
        currents={k: np.asarray(v, dtype=np.float64) for k, v in node.currents.items()},
        fixed_biases=dict(fixed_biases or {}),
        converged=bool(node.converged),
        metrics=dict(node.metrics),
        device_type=node.device_type,
        states=[SolveResult(node.last_state)] if node.last_state is not None else [],
        csv_path=Path(node.csv_path) if node.csv_path else None,
        fields_path=Path(node.fields_path) if node.fields_path else None,
        output_dir=Path(run.output_dir),
        flow_run=run,
    )


# --------------------------------------------------------------------------- #
# Unified Device Object (pure Python OR loaded deck)
# --------------------------------------------------------------------------- #

class Device:
    """Unified semiconductor device handle for Python scripts, Jupyter, and the CLI REPL."""

    def __init__(
        self,
        mesh: Mesh2D | None = None,
        device_type: str = "custom",
        config: SolverConfig | None = None,
        temperature_K: float = 300.0,
        loaded_deck: LoadedDeck | None = None,
        params: Mapping[str, Any] | None = None,
        output_root: str | Path = "results/interactive",
    ) -> None:
        self.mesh = mesh
        self.device_type = device_type
        self.config = config or SolverConfig()
        self.temperature_K = float(temperature_K)
        self.deck = loaded_deck
        self.params: dict[str, Any] = dict(loaded_deck.params) if loaded_deck else {}
        if params:
            self.params.update(params)
        self.overrides: dict[str, Any] = {}
        self.output_root = Path(output_root)
        self.last_result: SolveResult | SweepResult | None = None

    @classmethod
    def from_mesh(cls, mesh: Mesh2D, device_type: str = "custom", **kwargs: Any) -> "Device":
        return cls(mesh=mesh, device_type=device_type, **kwargs)

    @classmethod
    def from_structure(cls, structure: Structure, device_type: str = "custom", **kwargs: Any) -> "Device":
        return cls(mesh=structure.build(), device_type=device_type, **kwargs)

    @classmethod
    def from_deck(
        cls,
        path: str | Path,
        params: Mapping[str, Any] | None = None,
        output_root: str | Path = "results/interactive",
    ) -> "Device":
        loaded = load_deck(path, params=params)
        return cls(
            mesh=None,
            device_type=loaded.device_type or "deck",
            loaded_deck=loaded,
            params=params,
            output_root=output_root,
        )

    def set(self, key: str, value: Any) -> Any:
        """Set a workbench @param@, dotted TOML override (device.Na, solve.stop), or SolverConfig option."""
        val = _coerce_scalar(value)
        if "." in key:
            self.overrides[key] = val
            return val
        self.params[key] = val
        if self.deck is not None and self.deck.toml_text:
            cfg = tomllib.loads(self.deck.toml_text)
            for sec in ("device", "physics", "solve"):
                if isinstance(cfg.get(sec), dict) and key in cfg[sec]:
                    self.overrides[f"{sec}.{key}"] = val
        if hasattr(self.config, key):
            setattr(self.config, key, val)
        return val

    def set_models(
        self,
        *,
        mobility: str | None = None,
        srh: bool | None = None,
        auger: bool | None = None,
        statistics: str | None = None,
        bgn: str | None = None,
        traps: bool | None = None,
        incomplete_ionization: bool | None = None,
        T: float | None = None,
        linear_solver: str | None = None,
        max_iter: int | None = None,
        **extra: Any,
    ) -> "Device":
        """Configure physical and numerical models cleanly for both Python-built and deck-loaded devices."""
        mapping = {
            "mobility_model": mobility,
            "enable_srh": srh,
            "enable_auger": auger,
            "statistics": statistics,
            "bgn_model": bgn,
            "enable_traps": traps,
            "enable_incomplete_ionization": incomplete_ionization,
            "linear_solver": linear_solver,
            "max_newton_iter": max_iter,
        }
        for attr, val in mapping.items():
            if val is not None:
                setattr(self.config, attr, val)
                if self.deck is not None:
                    self.overrides[f"physics.{attr}"] = val
        if T is not None:
            self.temperature_K = float(T)
            if self.deck is not None:
                self.overrides["physics.T"] = float(T)
        for k, val in extra.items():
            if hasattr(self.config, k):
                setattr(self.config, k, val)
            if self.deck is not None:
                self.overrides[f"physics.{k}"] = val
        return self

    def vars(self) -> dict[str, Any]:
        """Return active parameters and overrides."""
        return {"params": dict(self.params), "overrides": dict(self.overrides)}

    def _mark(self, result: Any) -> Any:
        cal = getattr(self, "_calibration", None)
        if cal:
            import copy
            result.calibration = copy.deepcopy(cal)
        return result

    def info(self) -> dict[str, Any]:
        """Return a summary of the device, active parameters, and last result."""
        out: dict[str, Any] = {
            "loaded": True,
            "device_type": self.device_type,
            "params": dict(self.params),
            "overrides": dict(self.overrides),
            "temperature_K": self.temperature_K,
            "mobility_model": self.config.mobility_model,
            "statistics": self.config.statistics,
        }
        if self.deck is not None:
            out["path"] = str(self.deck.source_path)
            out["kind"] = self.deck.kind
            out["notes"] = list(self.deck.notes)
        if self.mesh is not None:
            out["mesh"] = {"nx": self.mesh.nx, "ny": self.mesh.ny, "contacts": sorted(self.mesh.contacts.keys())}
        if isinstance(self.last_result, SweepResult):
            out["last_run"] = {
                "converged": self.last_result.converged,
                "bias_terminal": self.last_result.terminal,
                "points": int(len(self.last_result.voltages)),
                "metrics": dict(self.last_result.metrics),
                "csv_path": str(self.last_result.csv_path) if self.last_result.csv_path else "",
                "fields_path": str(self.last_result.fields_path) if self.last_result.fields_path else "",
            }
        elif isinstance(self.last_result, SolveResult):
            out["last_run"] = {
                "converged": self.last_result.converged,
                "biases": self.last_result.biases,
                "currents": self.last_result.currents,
            }
        if getattr(self, "_calibration", None):
            out["status"] = "calibrated"
            out["calibration"] = dict(self._calibration)
        return out

    def _write_calibration(self, sw: SweepResult) -> None:
        if sw.calibration and sw.flow_run is not None:
            import json
            mp = Path(sw.flow_run.manifest_path)
            data = json.loads(mp.read_text(encoding="utf-8"))
            data["status"] = "calibrated"
            data["calibration"] = sw.calibration
            mp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def _make_solver(self) -> DeviceSolver2D:
        if self.mesh is None:
            raise RuntimeError("This Device has no in-memory Mesh2D.")
        return DeviceSolver2D(self.mesh, mat=MaterialParams(T=self.temperature_K), config=self.config)

    def solve(
        self,
        bias: Mapping[str, float] | None = None,
        output_root: str | Path | None = None,
    ) -> SolveResult | SweepResult:
        """Solve a single bias point (when bias={...} or mesh-backed) or run a loaded deck."""
        if self.mesh is not None:
            solver = self._make_solver()
            if not bias:
                raw = solver.solve_equilibrium({k: 0.0 for k in self.mesh.contacts})
            else:
                solver.solve_equilibrium({k: 0.0 for k in self.mesh.contacts})
                raw = solver.solve_bias({k: float(v) for k, v in bias.items()})
            res = self._mark(SolveResult(raw))
            self.last_result = res
            return res

        assert self.deck is not None
        out_root = Path(output_root) if output_root is not None else self.output_root
        refreshed = load_deck(self.deck.source_path, params=self.params)
        self.deck = refreshed
        if self.overrides and refreshed.toml_text:
            cfg = tomllib.loads(refreshed.toml_text)
            for dotted, val in self.overrides.items():
                sec, _, k = dotted.partition(".")
                if k:
                    cfg.setdefault(sec, {})[k] = val
            patched_toml = _emit_toml(cfg, ["Device API run with parameter overrides"])
            out_root.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", suffix=".toml", dir=out_root, delete=False, encoding="utf-8") as tf:
                tf.write(patched_toml)
                tmp_path = Path(tf.name)
            try:
                flow_res = FlowRunner(output_root=out_root).run_toml(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            flow_res = run_compatible_deck(refreshed.source_path, output_root=out_root, params=self.params)
        fixed_b = refreshed.converted.fixed_biases if refreshed.converted else {}
        sw = self._mark(_sweep_from_flow(flow_res, fixed_biases=fixed_b))
        self.last_result = sw
        self._write_calibration(sw)
        return sw

    def sweep(
        self,
        terminal: str,
        values_or_start: Sequence[float] | np.ndarray | float,
        stop: float | None = None,
        steps: int = 21,
        fixed: Mapping[str, float] | None = None,
        output_root: str | Path | None = None,
    ) -> SweepResult:
        """Run a quasi-stationary DC bias sweep on one terminal.

        Accepts either ``dev.sweep("gate", np.linspace(0, 2, 21), fixed={"drain": 0.05})``
        or ``dev.sweep("gate", 0.0, 2.0, 21, fixed={"drain": 0.05})``.
        """
        if stop is not None:
            vals = np.linspace(float(values_or_start), float(stop), int(steps))
        else:
            vals = np.asarray(values_or_start, dtype=np.float64).ravel()
            if vals.size == 0:
                raise ValueError("Sweep voltage array must be non-empty")
        fixed_b = {k: float(v) for k, v in (fixed or {}).items()}

        if self.mesh is not None:
            solver = self._make_solver()
            raw_states = solver.sweep_bias(terminal, vals, fixed_biases=fixed_b, reset_equilibrium=True)
            term_names = sorted(self.mesh.contacts.keys())
            currents = {
                t: np.asarray([float(st.currents.get(t, 0.0)) for st in raw_states], dtype=np.float64)
                for t in term_names
            }
            converged = all(st.converged for st in raw_states)
            metrics: dict[str, float] = {}
            try:
                if self.device_type == "pn_diode" and "anode" in currents:
                    metrics = extract_diode_ideality(vals, currents["anode"], T=self.temperature_K)
                elif self.device_type == "mosfet" and terminal == "gate" and "drain" in currents:
                    metrics = extract_mosfet_metrics(vals, currents["drain"])
                elif "hemt" in self.device_type and terminal == "gate" and "drain" in currents:
                    metrics = extract_hemt_metrics(vals, currents["drain"])
            except Exception:
                pass
            sw = SweepResult(
                terminal=terminal,
                voltages=vals,
                currents=currents,
                fixed_biases=fixed_b,
                converged=converged,
                metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
                device_type=self.device_type,
                states=[SolveResult(st) for st in raw_states],
                output_dir=Path(output_root) if output_root is not None else None,
            )
            self._mark(sw)
            self.last_result = sw
            return sw

        # Deck-backed sweep override
        self.overrides["solve.terminal"] = str(terminal)
        self.overrides["solve.start"] = float(vals[0])
        self.overrides["solve.stop"] = float(vals[-1])
        self.overrides["solve.steps"] = int(len(vals))
        if fixed_b:
            self.overrides["solve.fixed_biases"] = fixed_b
        res = self.solve(output_root=output_root)
        assert isinstance(res, SweepResult)
        return res


# --------------------------------------------------------------------------- #
# Top-level Convenience Functions
# --------------------------------------------------------------------------- #

def _remember_builder(dev: Device, factory: Any, args: dict[str, Any], extra: dict[str, Any], builder: Any = None) -> Device:
    """Keep builder arguments so calibration can rebuild only explicitly selected parameters."""
    import inspect
    target = builder or factory
    sig = inspect.signature(target)
    defaults: dict[str, Any] = {}
    for name, par in sig.parameters.items():
        if par.kind in (par.POSITIONAL_OR_KEYWORD, par.KEYWORD_ONLY):
            defaults[name] = par.default
    values = {k: v for k, v in defaults.items() if v is not inspect.Parameter.empty}
    values.update(args)
    dev._builder = {"factory": factory, "values": values, "extra": dict(extra), "allowed": list(defaults)}  # type: ignore[attr-defined]
    return dev


def load(
    path: str | Path,
    params: Mapping[str, Any] | None = None,
    output_root: str | Path = "results/interactive",
) -> Device:
    """Load any supported TCAD deck (.toml, .otd, .otp, or existing TCAD .cmd) as a Device."""
    return Device.from_deck(path, params=params, output_root=output_root)


def pn_diode(
    length_um: float = 2.0,
    height_um: float = 0.5,
    junction_um: float = 1.0,
    Na: float = 1.0e16,
    Nd: float = 1.0e16,
    nx_half: int = 30,
    ny: int = 5,
    width_cm: float = 1.0,
    **kwargs: Any,
) -> Device:
    """Build a 2D abrupt Si PN junction diode Device purely in Python."""
    mesh = build_pn_diode_2d(
        length_um=length_um, height_um=height_um, junction_um=junction_um,
        Na=Na, Nd=Nd, nx_half=nx_half, ny=ny, width_cm=width_cm,
    )
    args = dict(locals())
    extra = args.pop("kwargs")
    args.pop("mesh")
    return _remember_builder(Device.from_mesh(mesh, device_type="pn_diode", **extra), pn_diode, args, extra)


def mosfet(
    L_gate_um: float = 1.0,
    L_sd_um: float = 0.5,
    H_si_um: float = 0.8,
    t_ox_nm: float = 15.0,
    xj_um: float = 0.15,
    Na_sub: float = 1.0e17,
    Nd_sd: float = 1.0e19,
    workfunction_shift: float = 0.0,
    width_cm: float = 1.0,
    **kwargs: Any,
) -> Device:
    """Build a 2D planar Si n-MOSFET Device purely in Python."""
    mesh = build_mosfet_2d(
        L_gate_um=L_gate_um, L_sd_um=L_sd_um, H_si_um=H_si_um,
        t_ox_nm=t_ox_nm, xj_um=xj_um, Na_sub=Na_sub, Nd_sd=Nd_sd,
        workfunction_shift=workfunction_shift, width_cm=width_cm,
    )
    args = dict(locals())
    extra = args.pop("kwargs")
    args.pop("mesh")
    return _remember_builder(Device.from_mesh(mesh, device_type="mosfet", **extra), mosfet, args, extra)



def pmos(
    L_gate_um: float = 1.0,
    L_sd_um: float = 0.5,
    H_si_um: float = 0.8,
    t_ox_nm: float = 15.0,
    xj_um: float = 0.15,
    Nd_sub: float = 1.0e17,
    Na_sd: float = 1.0e19,
    workfunction_shift: float = 0.0,
    width_cm: float = 1.0,
    **kwargs: Any,
) -> Device:
    """Build a 2D planar Si p-MOSFET Device purely in Python."""
    mesh = build_pmos_2d(
        L_gate_um=L_gate_um, L_sd_um=L_sd_um, H_si_um=H_si_um,
        t_ox_nm=t_ox_nm, xj_um=xj_um, Nd_sub=Nd_sub, Na_sd=Na_sd,
        workfunction_shift=workfunction_shift, width_cm=width_cm,
    )
    args = dict(locals())
    extra = args.pop("kwargs")
    args.pop("mesh")
    return _remember_builder(Device.from_mesh(mesh, device_type="pmos", **extra), pmos, args, extra)


def gan_hemt(
    mode: str = "dmode",
    **kwargs: Any,
) -> Device:
    """Build a 2D AlGaN/GaN HEMT Device ("dmode" or "pgate") purely in Python."""
    if mode == "pgate":
        mesh = build_gan_hemt_pgate_2d(**kwargs)
        dev = Device.from_mesh(mesh, device_type="gan_hemt_pgate", config=SolverConfig(mobility_model="gan_2deg", statistics="fermi"))
    else:
        mesh = build_gan_hemt_dmode_2d(**kwargs)
        dev = Device.from_mesh(mesh, device_type="gan_hemt_dmode", config=SolverConfig(mobility_model="gan_2deg", statistics="fermi"))
    fn = build_gan_hemt_pgate_2d if mode == "pgate" else build_gan_hemt_dmode_2d

    def rebuild(**changed: Any) -> Device:
        newmesh = fn(**changed)
        return Device.from_mesh(newmesh, device_type=dev.device_type)

    return _remember_builder(dev, rebuild, dict(kwargs), {}, builder=fn)


from simtcad.measurements import Measurement, convert_current, discover_measurements, load_measurement  # noqa: E402
from simtcad.comparison import Comparison, compare  # noqa: E402
from simtcad.calibration import CalibrationResult, calibrate  # noqa: E402


__all__ = [
    "Measurement",
    "Comparison",
    "CalibrationResult",
    "load_measurement",
    "discover_measurements",
    "convert_current",
    "compare",
    "calibrate",
    "Device",
    "Structure",
    "SolveResult",
    "SweepResult",
    "SolverConfig",
    "load",
    "pn_diode",
    "mosfet",
    "gan_hemt",
]
