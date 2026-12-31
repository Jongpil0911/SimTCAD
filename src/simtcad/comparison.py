"""Comparison of simulated sweeps against measured or reference curves."""

from __future__ import annotations

import base64
import csv
from dataclasses import dataclass, field
import html
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from simtcad.measurements import Measurement, convert_current, current_factor


def _clean(v: float) -> float | None:
    return None if v is None or not np.isfinite(v) else float(v)


def _sorted_curve(x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    if xa.size != ya.size:
        raise ValueError("Voltage and current arrays must have the same length")
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[ok], ya[ok]
    if xa.size < 2:
        raise ValueError("A curve needs at least two finite points")
    order = np.argsort(xa, kind="stable")
    xa, ya = xa[order], ya[order]
    uniq, inv = np.unique(xa, return_inverse=True)
    if uniq.size < xa.size:
        sums = np.zeros_like(uniq)
        np.add.at(sums, inv, ya)
        ya = sums / np.bincount(inv)
        xa = uniq
    if xa.size < 2:
        raise ValueError("A curve needs at least two distinct voltages")
    return xa, ya


def _interp_mag(xq: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Interpolate current magnitude; logarithmic where both endpoints are nonzero."""
    a = np.abs(y)
    out = np.interp(xq, x, a)
    idx = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    lo, hi = a[idx], a[idx + 1]
    good = (lo > 0) & (hi > 0) & (xq >= x[0]) & (xq <= x[-1])
    t = (xq[good] - x[idx[good]]) / (x[idx[good] + 1] - x[idx[good]])
    out[good] = np.exp(np.log(lo[good]) + t * (np.log(hi[good]) - np.log(lo[good])))
    return out


def simulation_width_cm(sweep: Any) -> float:
    for st in reversed(getattr(sweep, "states", []) or []):
        mesh = getattr(st.raw, "mesh", None)
        if mesh is not None and hasattr(mesh, "width"):
            return float(mesh.width)
    run = getattr(sweep, "flow_run", None)
    if run is not None and run.nodes:
        node = run.nodes[0]
        if "width_cm" in node.settings:
            return float(node.settings["width_cm"])
        dev = node.settings.get("device", {})
        if "width_cm" in dev:
            return float(dev["width_cm"])
    return 1.0


def _sim_mode(sweep: Any) -> str:
    run = getattr(sweep, "flow_run", None)
    if run is not None and run.nodes:
        st = run.nodes[0].settings
        return str(st.get("mode") or st.get("solve", {}).get("mode") or "")
    return ""


def _sim_current(sweep: Any, terminal: str | None) -> np.ndarray:
    if terminal:
        return np.asarray(sweep.currents[terminal], dtype=float)
    for name in ("drain", "anode", "abs_I_drain"):
        if name in sweep.currents:
            return np.asarray(sweep.currents[name], dtype=float)
    return np.asarray(next(iter(sweep.currents.values())), dtype=float)


def _crossing(x: np.ndarray, a: np.ndarray, level: float) -> float:
    """First voltage at which magnitude a crosses level, scanning in array order."""
    for i in range(len(x)):
        if i == 0:
            if a[0] == level:
                return float(x[0])
            continue
        a0, a1 = a[i - 1], a[i]
        if (a0 <= level <= a1) or (a1 <= level <= a0):
            if a1 == a0:
                return float(x[i])
            if a0 > 0 and a1 > 0 and level > 0:
                t = (np.log(level) - np.log(a0)) / (np.log(a1) - np.log(a0))
            else:
                t = (level - a0) / (a1 - a0)
            return float(x[i - 1] + t * (x[i] - x[i - 1]))
    return float("nan")


def _breakdown(x: np.ndarray, a: np.ndarray, level: float) -> float:
    """Scan away from the voltage closest to zero along both branches."""
    k = int(np.argmin(np.abs(x)))
    hits = [
        _crossing(x[k:], a[k:], level),
        _crossing(x[k::-1], a[k::-1], level),
    ]
    hits = [h for h in hits if np.isfinite(h)]
    return float(min(hits, key=abs)) if hits else float("nan")


def extract_metrics(
    x: np.ndarray,
    y: np.ndarray,
    *,
    kind: str,
    polarity: int,
    vth_current: float,
    bv_current: float,
) -> dict[str, float]:
    """Extract Vth [V], SS [mV/dec], Ion, Ioff and BV from a curve in magnitude units.

    polarity=+1 means the on state is at the upper end of the voltage range.
    """
    a = np.abs(np.asarray(y, dtype=float))
    xx = np.asarray(x, dtype=float)
    if polarity < 0:
        xx, a = xx[::-1], a[::-1]
    out = {"Vth": float("nan"), "SS": float("nan"), "Ion": float(a[-1]), "Ioff": float(a[0]), "BV": float("nan")}
    if kind == "transfer":
        out["Vth"] = _crossing(xx, a, vth_current)
        # Subthreshold swing: fit the region below the threshold current and
        # above the leakage floor when possible.
        lo = max(float(a[0]), 0.0)
        mask = (a > 0) & (a <= vth_current)
        if lo > 0:
            above = mask & (a >= lo * 3.0)
            if np.count_nonzero(above) >= 2:
                mask = above
        if np.count_nonzero(mask) >= 2:
            vx, ly = xx[mask], np.log10(a[mask])
            if np.ptp(vx) > 0:
                slope = np.polyfit(vx, ly, 1)[0]
                if abs(slope) > 1e-15:
                    out["SS"] = float(abs(1000.0 / slope))
    if kind == "breakdown":
        order = np.argsort(x)
        out["BV"] = _breakdown(np.asarray(x)[order], np.abs(np.asarray(y))[order], bv_current)
    return out


@dataclass
class CurveComparison:
    name: str
    simulation_label: str
    sim_x: np.ndarray
    sim_y: np.ndarray
    ref_x: np.ndarray
    ref_y: np.ndarray
    x: np.ndarray
    sim_at_x: np.ndarray
    ref_at_x: np.ndarray
    metrics: dict[str, float | None]
    extracted: dict[str, dict[str, float | None]]


@dataclass
class Comparison:
    """Result of comparing one or more simulated sweeps with reference data."""

    measurement: Measurement
    curves: list[CurveComparison]
    unit: str = "A/cm"
    kind: str = "transfer"
    settings: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    calibration: dict[str, Any] | None = None

    @property
    def metrics(self) -> dict[str, float | None]:
        """Error metrics of the first compared curve (all curves are in .curves)."""
        return self.curves[0].metrics

    @property
    def extracted(self) -> dict[str, dict[str, float | None]]:
        return self.curves[0].extracted

    @property
    def calibrated(self) -> bool:
        return self.calibration is not None

    def summary(self) -> dict[str, Any]:
        return {
            "status": "calibrated" if self.calibrated else "uncalibrated",
            "kind": self.kind,
            "current_unit": self.unit,
            "difference": "simulation - reference",
            "reference": self.measurement.provenance(),
            "settings": self.settings,
            "curves": {c.name: {"metrics": c.metrics, "extracted": c.extracted} for c in self.curves},
            "calibration": self.calibration,
            "warnings": list(self.warnings),
        }

    def __repr__(self) -> str:
        lines = [f"Comparison ({'calibrated' if self.calibrated else 'uncalibrated'}), unit={self.unit}"]
        for c in self.curves:
            lines.append(f"  {c.name}: {c.metrics}")
            for k, v in c.extracted.items():
                lines.append(f"    {k}: {v}")
        for w in self.warnings:
            lines.append(f"  warning: {w}")
        return "\n".join(lines)

    def _sim_title(self) -> str:
        return "simulation (calibrated)" if self.calibrated else "simulation"

    def _ref_title(self) -> str:
        m = self.measurement
        label = m.tag
        if m.tag == "simulated-literature":
            label += f" ({m.meta.get('tool')}, {m.meta.get('model')})"
        bits = [str(m.source[k]) for k in ("doi", "figure", "curve") if m.source.get(k)]
        if bits:
            label += " [" + ", ".join(bits) + "]"
        return label

    def plot(self, out: str | Path | None = None, backend: str = "auto") -> tuple[Path, Any]:
        """Overlay plot with linear and logarithmic current axes; PNG or Plotly HTML."""
        use_plotly = backend == "plotly" or (out is not None and str(out).lower().endswith(".html"))
        dest = Path(out) if out is not None else Path("comparison.html" if use_plotly else "comparison.png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        many = len(self.curves) > 1
        title = "Simulation vs reference"
        if self.calibrated:
            title += " (calibrated)"

        def names(c: CurveComparison) -> tuple[str, str]:
            suffix = f" - {c.name}" if many else ""
            return self._sim_title() + suffix, self._ref_title() + suffix

        if use_plotly:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots

            fig = make_subplots(rows=1, cols=2, subplot_titles=("linear", "log"))
            palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
            for i, c in enumerate(self.curves):
                color = palette[i % len(palette)]
                sl, rl = names(c)
                for col in (1, 2):
                    fig.add_trace(go.Scatter(x=c.sim_x, y=np.maximum(np.abs(c.sim_y), 1e-30) if col == 2 else c.sim_y,
                                             mode="lines", name=sl, line={"color": color},
                                             showlegend=col == 1, legendgroup=f"s{i}"), row=1, col=col)
                    fig.add_trace(go.Scatter(x=c.ref_x, y=np.maximum(np.abs(c.ref_y), 1e-30) if col == 2 else c.ref_y,
                                             mode="markers", name=rl, line={"color": color},
                                             marker={"symbol": "circle-open"},
                                             showlegend=col == 1, legendgroup=f"r{i}"), row=1, col=col)
            fig.update_xaxes(title_text=f"{self.measurement.x_name} [V]")
            fig.update_yaxes(title_text=f"Current magnitude [{self.unit}]")
            fig.update_yaxes(type="log", row=1, col=2)
            fig.update_layout(title=title, template="plotly_white")
            fig.write_html(str(dest), include_plotlyjs="cdn")
            return dest, fig

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from simtcad.viz.plotter import apply_ieee_style

        apply_ieee_style()
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), dpi=300)
        for i, c in enumerate(self.curves):
            color = f"C{i % 10}"
            sl, rl = names(c)
            for ax in axes:
                ax.plot(c.sim_x, c.sim_y, "-", color=color, linewidth=1.2, label=sl)
                ax.plot(c.ref_x, c.ref_y, "o", color=color, markersize=3, markerfacecolor="none", label=rl)
        axes[0].set_title("linear")
        axes[1].set_title("log")
        axes[1].set_yscale("log")
        for ax in axes:
            ax.set_xlabel(f"{self.measurement.x_name} (V)")
            ax.set_ylabel(f"|I| ({self.unit})")
            ax.grid(True, alpha=0.3)
        axes[1].legend(fontsize=6, loc="best")
        fig.suptitle(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(dest, dpi=300)
        plt.close(fig)
        return dest, fig

    def export(self, out_dir: str | Path = "results/comparison") -> dict[str, Path]:
        """Write comparison CSV files, JSON metadata, PNG, and a self-contained HTML report."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        status = "calibrated" if self.calibrated else "uncalibrated"
        tag = self.measurement.tag
        curves_p = d / "comparison_curves.csv"
        metrics_p = d / "comparison_metrics.csv"
        with curves_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["curve", "voltage_V", f"simulation_current_{self.unit}",
                        f"reference_current_{self.unit}", "reference_tag", "simulation_status"])
            for c in self.curves:
                for xx, s, r in zip(c.x, c.sim_at_x, c.ref_at_x):
                    w.writerow([c.name, f"{xx:.8g}", f"{s:.8e}", f"{r:.8e}", tag, status])

        def fmt(v: Any) -> str:
            return "" if v is None else f"{float(v):.8e}"

        metric_rows: list[list[str]] = []
        for c in self.curves:
            for k, v in c.metrics.items():
                metric_rows.append([c.name, k, "", "", fmt(v), tag, status])
            for k, v in c.extracted.items():
                metric_rows.append([c.name, k, fmt(v["simulation"]), fmt(v["reference"]),
                                    fmt(v["difference"]), tag, status])
        with metrics_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["curve", "metric", "simulation", "reference", "value_or_difference",
                        "reference_tag", "simulation_status"])
            w.writerows(metric_rows)

        json_p = d / "comparison.json"
        json_p.write_text(json.dumps(self.summary(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        png_p, _ = self.plot(d / "comparison.png")
        img = base64.b64encode(png_p.read_bytes()).decode("ascii")

        def esc(v: Any) -> str:
            return html.escape(str(v))

        trs = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in row[:5]) + "</tr>" for row in metric_rows)
        prov = esc(json.dumps(self.measurement.provenance(), indent=2, ensure_ascii=False, default=str))
        extra = ""
        if self.calibrated:
            extra = "<h2>Calibration</h2><pre>" + esc(json.dumps(self.calibration, indent=2, default=str)) + "</pre>"
        warn = ""
        if self.warnings:
            warn = "<h2>Warnings</h2><ul>" + "".join(f"<li>{esc(v)}</li>" for v in self.warnings) + "</ul>"
        defs = esc(json.dumps(self.settings, indent=2, default=str))
        page = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Comparison report</title>"
            "<style>body{font-family:sans-serif;margin:2em}table{border-collapse:collapse}"
            "td,th{border:1px solid #bbb;padding:4px 8px}img{max-width:100%}</style></head><body>"
            f"<h1>Comparison report</h1><p>Simulation status: <b>{status}</b>. "
            f"Reference: <b>{esc(tag)}</b>. Current unit: {esc(self.unit)}. "
            "Differences are simulation minus reference.</p>"
            f"<img alt='overlay' src='data:image/png;base64,{img}'>"
            f"<h2>Metrics</h2><table><tr><th>curve</th><th>metric</th><th>simulation</th>"
            f"<th>reference</th><th>value / difference</th></tr>{trs}</table>"
            f"<h2>Extraction settings</h2><pre>{defs}</pre>"
            f"<h2>Reference provenance</h2><pre>{prov}</pre>{extra}{warn}</body></html>"
        )
        html_p = d / "comparison.html"
        html_p.write_text(page, encoding="utf-8")
        return {"curves_csv": curves_p, "metrics_csv": metrics_p, "json": json_p, "png": png_p, "html": html_p}

    report = export



def compare(
    sweep: Any,
    measurement: Measurement,
    *,
    curve: str | None = None,
    terminal: str | None = None,
    unit: str = "A/cm",
    kind: str | None = None,
    vth_current: float | None = None,
    bv_current: float | None = None,
    subthreshold_range: tuple[float, float] | None = None,
    on_range: tuple[float, float] | None = None,
    current_floor: float | None = None,
    simulation_unit: str | None = None,
) -> Comparison:
    """Compare a simulation sweep (or several sweeps) with reference data.

    sweep may be one SweepResult, a list of SweepResults matched by drain bias,
    or a mapping from reference curve name to SweepResult.
    vth_current and bv_current are given in the output unit. Defaults are
    1e-6 A/cm for Vth (constant current) and 1e-4 A/cm for BV.
    """
    if not isinstance(measurement, Measurement):
        raise TypeError("measurement must be a Measurement returned by load_measurement()")
    w = measurement.width_cm
    # Validate the requested output unit now.
    unit_scale = current_factor(unit, w)
    warnings_out = list(measurement.warnings)

    refs = measurement.curves
    selected = dict(refs)
    if curve is not None:
        if curve not in refs:
            raise KeyError(f"Unknown reference curve {curve!r}; available: {list(refs)}")
        selected = {curve: refs[curve]}

    pairs: list[tuple[str, Any]] = []

    def match(sw: Any, candidates: Mapping[str, Any]) -> str | None:
        if len(candidates) == 1:
            return next(iter(candidates))
        vd = getattr(sw, "fixed_biases", {}).get("drain")
        if vd is not None:
            hits = [n for n, c in candidates.items() if c.vd is not None and abs(c.vd - float(vd)) < 1e-9]
            if len(hits) == 1:
                return hits[0]
        return None

    if isinstance(measurement_sweep := sweep, Mapping):
        for n, sw in measurement_sweep.items():
            if n not in selected:
                if curve is not None:
                    continue
                raise KeyError(f"Unknown reference curve {n!r}; available: {list(refs)}")
            pairs.append((n, sw))
    elif isinstance(sweep, Sequence) and not isinstance(sweep, (str, bytes)):
        for sw in sweep:
            n = match(sw, selected)
            if n is None:
                raise ValueError(f"Cannot match simulation sweep (fixed biases {getattr(sw, 'fixed_biases', {})}) "
                                 f"to reference curves {list(selected)}; pass a mapping or curve=")
            pairs.append((n, sw))
    else:
        n = match(sweep, selected)
        if n is None:
            raise ValueError(f"Reference has multiple curves {list(selected)} and none matches the simulation's "
                             "drain bias; select one with compare(..., curve=...)")
        c = selected[n]
        vd = getattr(sweep, "fixed_biases", {}).get("drain")
        if c.vd is not None and vd is not None and getattr(sweep, "terminal", "") == "gate":
            if abs(c.vd - float(vd)) > 1e-9:
                warnings_out.append(f"Curve {n}: reference Vd={c.vd:g} V differs from simulation Vd={float(vd):g} V")
        pairs.append((n, sweep))
    if not pairs:
        raise ValueError("No curves to compare")

    skipped = [n for n in selected if n not in {p[0] for p in pairs}]
    if skipped:
        warnings_out.append(f"Reference curves not compared (no matching simulation): {skipped}")

    results: list[CurveComparison] = []
    calibrations: list[dict[str, Any]] = []
    kinds: list[str] = []
    settings: dict[str, Any] = {}

    for n, sw in pairs:
        ref = selected[n]
        sx, sy_raw = _sorted_curve(sw.voltages, _sim_current(sw, terminal))
        if simulation_unit is None:
            sw_width = getattr(sw, "current_unit", None)
            width = simulation_width_cm(sw)
            # Meshless breakdown results still store normalized data; width is recorded by the runner.
            sy_cm = sy_raw / width if not sw_width else convert_current(sy_raw, sw_width, "A/cm", width)
        else:
            sy_cm = convert_current(sy_raw, simulation_unit, "A/cm", w)
        sy = np.abs(sy_cm) / unit_scale
        ry_signed = np.asarray(ref.y, dtype=float)
        ry = np.abs(ry_signed) / unit_scale
        rx = np.asarray(ref.x, dtype=float)

        this_kind = kind or measurement.meta.get("analysis") or measurement.meta.get("kind")
        if not this_kind:
            if _sim_mode(sw) == "breakdown" or bv_current is not None:
                this_kind = "breakdown"
            elif getattr(sw, "terminal", "") == "gate" or measurement.x_name.lower().startswith(("vg", "vgs", "v_gate")):
                this_kind = "transfer"
            else:
                this_kind = "iv"
        if this_kind not in ("transfer", "breakdown", "iv"):
            raise ValueError(f"Unknown comparison kind {this_kind!r}; expected transfer, breakdown, or iv")
        kinds.append(str(this_kind))

        lo = max(float(sx[0]), float(rx[0]))
        hi = min(float(sx[-1]), float(rx[-1]))
        if not hi > lo:
            raise ValueError(f"Curve {n}: simulation and reference voltage ranges do not overlap")
        tol = 1e-12
        mask = (rx >= lo - tol) & (rx <= hi + tol)
        xx = rx[mask]
        if xx.size < 2:
            raise ValueError(f"Curve {n}: fewer than two reference points overlap the simulation")
        if mask.sum() < rx.size:
            warnings_out.append(f"Curve {n}: {int(rx.size - mask.sum())} reference point(s) outside the simulated range excluded")
        rr = ry[mask]
        ss = np.abs(_interp_mag(xx, sx, sy))

        if this_kind == "breakdown":
            # For breakdown, use the endpoint farthest from zero as the high-current end.
            polarity = 1 if abs(xx[-1]) >= abs(xx[0]) else -1
        else:
            left, right = abs(rr[0]), abs(rr[-1])
            polarity = 1 if right >= left else -1
        pol_meta = str(measurement.meta.get("polarity", "")).lower()
        if pol_meta in ("p", "pmos", "-1"):
            polarity = -1
        elif pol_meta in ("n", "nmos", "1"):
            polarity = 1

        vc = (1e-6 / unit_scale) if vth_current is None else float(vth_current)
        bc = (1e-4 / unit_scale) if bv_current is None else float(bv_current)
        sim_m = extract_metrics(xx, ss, kind=str(this_kind), polarity=polarity, vth_current=vc, bv_current=bc)
        ref_m = extract_metrics(xx, rr, kind=str(this_kind), polarity=polarity, vth_current=vc, bv_current=bc)

        # Shared regions defined from the reference curve.
        if subthreshold_range is not None:
            a0, a1 = sorted(map(float, subthreshold_range))
            sub = (xx >= a0) & (xx <= a1)
        elif this_kind == "transfer":
            sub = rr <= vc
        elif this_kind == "breakdown":
            sub = rr <= bc
        else:
            sub = rr <= 0.1 * float(np.max(rr))
        if on_range is not None:
            a0, a1 = sorted(map(float, on_range))
            on = (xx >= a0) & (xx <= a1)
        elif this_kind == "transfer":
            on = rr > vc
        elif this_kind == "breakdown":
            on = rr > bc
        else:
            on = rr > 0.1 * float(np.max(rr))

        floor = float(current_floor) if current_floor is not None else 0.0
        if floor > 0:
            s_log = np.maximum(ss, floor)
            r_log = np.maximum(rr, floor)
            logok = sub
        else:
            logok = sub & (ss > 0) & (rr > 0)
            s_log, r_log = ss, rr
            if np.count_nonzero(sub & ~logok):
                warnings_out.append(f"Curve {n}: {int(np.count_nonzero(sub & ~logok))} zero-current point(s) "
                                    "excluded from logarithmic error; set current_floor to include them")
        rms_log = (float(np.sqrt(np.mean((np.log10(s_log[logok]) - np.log10(r_log[logok])) ** 2)))
                   if np.any(logok) else float("nan"))

        onok = on & (rr > floor)
        if np.any(onok):
            rel = (ss[onok] - rr[onok]) / rr[onok]
            rel_rms = float(np.sqrt(np.mean(rel ** 2)))
            rel_mean = float(np.mean(np.abs(rel)))
        else:
            rel_rms = rel_mean = float("nan")

        metrics = {
            "subthreshold_rms_log10": _clean(rms_log),
            "on_rms_relative_error": _clean(rel_rms),
            "on_mean_abs_relative_error": _clean(rel_mean),
            "n_subthreshold": int(np.count_nonzero(logok)),
            "n_on": int(np.count_nonzero(onok)),
        }
        extracted: dict[str, dict[str, float | None]] = {}
        for key in ("Vth", "SS", "Ion", "Ioff", "BV"):
            a, b = sim_m[key], ref_m[key]
            diff = a - b if np.isfinite(a) and np.isfinite(b) else float("nan")
            relative = diff / abs(b) if np.isfinite(diff) and b != 0 else float("nan")
            extracted[key] = {
                "simulation": _clean(a),
                "reference": _clean(b),
                "difference": _clean(diff),
                "relative_difference": _clean(relative),
            }
        if not getattr(sw, "converged", True):
            warnings_out.append(f"Curve {n}: simulation did not converge")
        cal = getattr(sw, "calibration", None)
        if cal:
            calibrations.append(cal)
        results.append(CurveComparison(
            name=n, simulation_label="simulation", sim_x=sx, sim_y=sy, ref_x=rx, ref_y=ry,
            x=xx, sim_at_x=ss, ref_at_x=rr, metrics=metrics, extracted=extracted,
        ))
        settings = {
            "kind": str(this_kind),
            "vth_current": vc,
            "bv_current": bc if this_kind == "breakdown" else None,
            "current_floor": current_floor,
            "subthreshold_range": list(subthreshold_range) if subthreshold_range else "automatic",
            "on_range": list(on_range) if on_range else "automatic",
            "units": {"Vth": "V", "SS": "mV/dec", "Ion": unit, "Ioff": unit, "BV": "V",
                      "subthreshold_rms_log10": "decades"},
            "extraction": "same definitions applied to both curves at the common reference voltages",
        }
    calibration = None
    if calibrations:
        calibration = calibrations[0]
        if len(calibrations) != len(pairs):
            warnings_out.append("Only some of the compared simulations are calibrated")
    return Comparison(measurement=measurement, curves=results, unit=unit, kind=kinds[0],
                      settings=settings, warnings=list(dict.fromkeys(warnings_out)), calibration=calibration)
