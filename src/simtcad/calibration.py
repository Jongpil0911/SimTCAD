"""Explicit, bounded calibration of selected device parameters."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import tempfile
import tomllib
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from simtcad.comparison import Comparison, compare
from simtcad.measurements import Measurement


@dataclass
class CalibrationResult:
    """Outcome of a bounded fit. All fitted outputs are marked calibrated."""

    device: Any
    initial: dict[str, float]
    parameters: dict[str, float]
    bounds: dict[str, tuple[float, float]]
    initial_comparison: Comparison
    comparison: Comparison
    simulations: dict[str, Any]
    evaluations: int
    success: bool
    message: str
    record: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return p


def _parameter_spec(name: str, spec: Any) -> tuple[float, float, str]:
    if isinstance(spec, Mapping):
        if "bounds" not in spec:
            raise ValueError(f"Parameter {name!r} requires explicit bounds")
        bounds = spec["bounds"]
        scale = str(spec.get("scale", "auto"))
    else:
        bounds = spec
        scale = "auto"
    try:
        lo, hi = (float(v) for v in bounds)
    except (TypeError, ValueError):
        raise ValueError(f"Parameter {name!r} requires bounds (lower, upper)") from None
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError(f"Invalid bounds for {name!r}: {bounds!r}")
    if scale == "auto":
        scale = "log" if lo > 0 and hi / lo >= 10.0 else "linear"
    if scale not in ("linear", "log"):
        raise ValueError(f"Unknown scale {scale!r} for {name!r}")
    if scale == "log" and lo <= 0:
        raise ValueError(f"Log scale for {name!r} requires positive bounds")
    return lo, hi, scale


def _deck_location(dev: Any, name: str) -> tuple[str, str | None]:
    """Return ('override', key) or ('param', key) after validating a deck parameter."""
    deck = dev.deck
    cfg = tomllib.loads(deck.toml_text) if deck.toml_text else {}
    if name.startswith(("device.", "physics.", "numerics.")):
        sec, _, key = name.partition(".")
        if not deck.toml_text:
            raise ValueError(f"Cannot set {name!r} on this native deck; use one of its @param@ names")
        if sec == "numerics":
            raise ValueError(f"Unsupported calibration section in {name!r}")
        section = cfg.get(sec, {})
        if key not in section:
            raise KeyError(f"Unknown calibration parameter {name!r}; available {sec} keys: {sorted(section)}")
        return "override", name
    if "." in name:
        raise ValueError(f"Calibration parameter {name!r} is not a device or physics parameter")
    src = deck.raw_text
    struct = ""
    for f in deck.structure_files:
        try:
            struct += "\n" + Path(f).read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    if re.search("@" + re.escape(name) + "@", src + "\n" + struct):
        return "param", name
    for sec in ("device", "physics"):
        if name in cfg.get(sec, {}):
            return "override", f"{sec}.{name}"
    raise KeyError(f"Unknown calibration parameter {name!r}")


def _get(dev: Any, name: str) -> float:
    if name in ("T", "temperature_K", "physics.T") and dev.mesh is not None:
        return float(dev.temperature_K)
    if dev.deck is not None:
        kind, key = _deck_location(dev, name)
        assert key is not None
        if kind == "param":
            if key in dev.params:
                return float(dev.params[key])
            raise KeyError(f"No initial value for parameter {key!r}")
        if key in dev.overrides:
            return float(dev.overrides[key])
        sec, _, k = key.partition(".")
        return float(tomllib.loads(dev.deck.toml_text)[sec][k])
    if dev.mesh is not None:
        b = getattr(dev, "_builder", None)
        key = name[len("device."):] if name.startswith("device.") else name
        if b is not None and key in b["allowed"] and key in b["values"]:
            v = b["values"][key]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"Parameter {name!r} is not numeric")
            if isinstance(v, int) and key.startswith(("n", "nx", "ny")):
                raise ValueError(f"Mesh count {name!r} cannot be calibrated")
            return float(v)
        m = re.fullmatch(r"contacts\.([^.]+)\.(workfunction_shift|workfunction_eV|barrier_height_eV)", name)
        if m:
            c = dev.mesh.contacts.get(m.group(1))
            if c is None:
                raise KeyError(f"Unknown contact in {name!r}")
            v = getattr(c, m.group(2))
            if v is None:
                raise ValueError(f"{name!r} has no initial value")
            return float(v)
    allowed = ["T"]
    b = getattr(dev, "_builder", None)
    if b is not None:
        allowed += list(b["allowed"])
    if dev.mesh is not None:
        allowed += [f"contacts.{c}.workfunction_shift" for c in dev.mesh.contacts]
    raise KeyError(f"Unknown calibration parameter {name!r}; allowed: {allowed}")


def _apply(base: Any, values: Mapping[str, float], out_root: Path) -> Any:
    """Create a trial device from the base device, changing only the given parameters."""
    b = getattr(base, "_builder", None)
    builder_changes: dict[str, float] = {}
    other: dict[str, float] = {}
    for name, val in values.items():
        key = name[len("device."):] if name.startswith("device.") else name
        if base.deck is None and b is not None and key in b["allowed"]:
            builder_changes[key] = float(val)
        else:
            other[name] = float(val)

    if builder_changes:
        assert b is not None
        args = dict(b["values"])
        args.update(builder_changes)
        extra = dict(b["extra"])
        extra.pop("config", None)
        extra.pop("temperature_K", None)
        trial = b["factory"](**args, **extra)
        trial.config = copy.deepcopy(base.config)
        trial.temperature_K = base.temperature_K
        trial.params = copy.deepcopy(base.params)
        trial.overrides = copy.deepcopy(base.overrides)
        # Preserve user modifications of gate contacts from the base mesh when the
        # contact itself is not part of the builder arguments.
    else:
        saved = base.last_result
        base.last_result = None
        try:
            trial = copy.deepcopy(base)
        finally:
            base.last_result = saved

    trial.output_root = out_root
    trial.last_result = None
    trial._calibration = None
    for name, val in other.items():
        if trial.mesh is not None:
            if name in ("T", "temperature_K", "physics.T"):
                trial.temperature_K = float(val)
                continue
            m = re.fullmatch(r"contacts\.([^.]+)\.(workfunction_shift|workfunction_eV|barrier_height_eV)", name)
            if m:
                setattr(trial.mesh.contacts[m.group(1)], m.group(2), float(val))
                continue
            raise KeyError(f"Unknown calibration parameter {name!r}")
        kind, key = _deck_location(trial, name)
        assert key is not None
        if kind == "param":
            trial.params[key] = float(val)
        else:
            trial.overrides[key] = float(val)
    return trial


def calibrate(
    device: Any,
    measurement: Measurement,
    parameters: Mapping[str, Any],
    *,
    terminal: str | None = None,
    fixed: Mapping[str, float] | None = None,
    curve: str | None = None,
    current: str | None = None,
    max_evals: int = 30,
    max_points: int = 41,
    initial: Mapping[str, float] | None = None,
    model: Callable[[Any, str, np.ndarray, Mapping[str, float]], Any] | None = None,
) -> CalibrationResult:
    """Fit only the explicitly listed parameters, each within user-supplied bounds.

    parameters maps a parameter name to (lower, upper) or to
    {"bounds": (lower, upper), "scale": "linear" | "log"}.
    The fitted values are stored on device and all subsequent results from it
    are marked calibrated.
    """
    if not parameters or not isinstance(parameters, Mapping):
        raise ValueError("calibrate() requires an explicit mapping of parameter names to bounds")
    if not isinstance(measurement, Measurement):
        raise TypeError("measurement must be a Measurement returned by load_measurement()")
    names = list(parameters)
    specs = {n: _parameter_spec(n, parameters[n]) for n in names}
    start: dict[str, float] = {}
    for n in names:
        v = float(initial[n]) if initial and n in initial else _get(device, n)
        lo, hi, _ = specs[n]
        if not lo <= v <= hi:
            raise ValueError(f"Initial value {v:g} of {n!r} is outside its bounds [{lo:g}, {hi:g}]")
        start[n] = v
    if initial:
        unknown = set(initial) - set(names)
        if unknown:
            raise ValueError(f"Initial values given for parameters that are not being fitted: {sorted(unknown)}")

    if curve is not None:
        if curve not in measurement.curves:
            raise KeyError(f"Unknown reference curve {curve!r}")
        curve_names = [curve]
    else:
        curve_names = list(measurement.curves)

    if terminal is None:
        last = getattr(device, "last_result", None)
        if last is not None and hasattr(last, "terminal") and last.terminal not in ("time", "depth_um"):
            terminal = str(last.terminal)
        elif getattr(device, "deck", None) is not None and device.deck.sweep_terminal:
            terminal = str(device.deck.sweep_terminal)
        else:
            xn = measurement.x_name.lower()
            if xn.startswith(("vg", "v_gate")):
                terminal = "gate"
            elif xn.startswith(("vd", "v_drain")):
                terminal = "drain"
            elif xn.startswith(("va", "v_anode")):
                terminal = "anode"
            else:
                raise ValueError("Cannot infer sweep terminal; pass terminal=")
    term = str(terminal)

    last = getattr(device, "last_result", None)
    base_fixed: dict[str, float] = dict(fixed) if fixed is not None else dict(getattr(last, "fixed_biases", {}) or {})
    base_fixed.pop(term, None)
    if not base_fixed and fixed is None and getattr(device, "deck", None) is not None and device.deck.converted:
        base_fixed = dict(device.deck.converted.fixed_biases)
        base_fixed.pop(term, None)

    grids: dict[str, np.ndarray] = {}
    fixed_by_curve: dict[str, dict[str, float]] = {}
    for n in curve_names:
        c = measurement.curves[n]
        if len(c.x) > max_points >= 2:
            idx = np.unique(np.linspace(0, len(c.x) - 1, max_points).round().astype(int))
            grids[n] = c.x[idx]
        else:
            grids[n] = c.x.copy()
        fb = dict(base_fixed)
        if term == "gate" and c.vd is not None:
            fb["drain"] = float(c.vd)
        fixed_by_curve[n] = fb

    def encode(vals: Mapping[str, float]) -> np.ndarray:
        z = []
        for n in names:
            lo, hi, sc = specs[n]
            v = vals[n]
            z.append((np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if sc == "log" else (v - lo) / (hi - lo))
        return np.asarray(z, dtype=float)

    def decode(z: Iterable[float]) -> dict[str, float]:
        out = {}
        for n, q in zip(names, z):
            q = float(min(1.0, max(0.0, q)))
            lo, hi, sc = specs[n]
            out[n] = float(np.exp(np.log(lo) + q * (np.log(hi) - np.log(lo)))) if sc == "log" else float(lo + q * (hi - lo))
        return out

    evaluations = 0
    best: dict[str, Any] = {"cost": float("inf")}

    # Contact modifications combined with rebuilding: carry over contact state later only if needed.
    with tempfile.TemporaryDirectory(prefix="tcad_calibration_") as td:
        tmp = Path(td)

        def run(vals: Mapping[str, float], root: Path) -> tuple[Any, dict[str, Any], Comparison]:
            trial = _apply(device, vals, root)
            sims: dict[str, Any] = {}
            for n in curve_names:
                if model is not None:
                    sim = model(trial, term, grids[n], fixed_by_curve[n])
                else:
                    sim = trial.sweep(term, grids[n], fixed=fixed_by_curve[n], output_root=root)
                if not sim.converged:
                    raise RuntimeError(f"Simulation did not converge for {n}")
                sims[n] = sim
            cmp = compare(sims, measurement, terminal=current)
            return trial, sims, cmp

        def residual(cmp: Comparison) -> np.ndarray:
            parts = []
            for c in cmp.curves:
                peak = max(float(np.max(c.ref_at_x)), 1e-30)
                floor = peak * 1e-12
                s = np.maximum(c.sim_at_x, floor)
                r = np.maximum(c.ref_at_x, floor)
                parts.append((np.log10(s) - np.log10(r)) / np.sqrt(len(c.x)))
            return np.concatenate(parts)

        initial_trial, initial_sims, initial_cmp = run(start, tmp / "initial")
        evaluations = 1
        best.update(cost=float(np.sum(residual(initial_cmp) ** 2)), values=dict(start))

        def fun(z: np.ndarray) -> np.ndarray:
            nonlocal evaluations
            vals = decode(z)
            if all(vals[n] == start[n] for n in names):
                return residual(initial_cmp)
            evaluations += 1
            try:
                _, _, cmp = run(vals, tmp / f"eval{evaluations}")
                res = residual(cmp)
                if not np.all(np.isfinite(res)):
                    raise RuntimeError("non-finite residual")
            except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
                return np.full(len(residual(initial_cmp)), 1e3)
            cost = float(np.sum(res ** 2))
            if cost < best["cost"]:
                best.update(cost=cost, values=dict(vals))
            return res

        from scipy.optimize import least_squares

        z0 = encode(start)
        # Starting exactly on a bound can stall the trust-region solver.
        # Probe a short distance inward and begin there if the fit improves;
        # the retained best value never gets worse than the user's initial value.
        if len(names) and np.any((z0 <= 1e-12) | (z0 >= 1.0 - 1e-12)):
            for fraction in (0.1, 0.3):
                zp = z0.copy()
                zp[zp <= 1e-12] = fraction
                zp[zp >= 1.0 - 1e-12] = 1.0 - fraction
                rp = fun(zp)
                if float(np.sum(rp ** 2)) < float(np.sum(fun(z0) ** 2)):
                    z0 = zp
                    break
        opt = least_squares(fun, z0, bounds=(np.zeros(len(names)), np.ones(len(names))),
                            max_nfev=max(1, int(max_evals)), diff_step=0.02, x_scale=1.0)

        fitted = {n: float(best["values"][n]) for n in names}
        rec: dict[str, Any] = {
            "status": "calibrated",
            "parameters": {
                n: {
                    "initial": start[n],
                    "fitted": fitted[n],
                    "lower": specs[n][0],
                    "upper": specs[n][1],
                    "scale": specs[n][2],
                    "at_bound": bool(min(abs(fitted[n] - specs[n][0]), abs(fitted[n] - specs[n][1]))
                                     <= 1e-6 * (specs[n][1] - specs[n][0])),
                }
                for n in names
            },
            "reference_file": str(measurement.path),
            "reference_tag": measurement.tag,
            "reference_source": dict(measurement.source),
            "curves": curve_names,
            "terminal": term,
            "objective": "RMS log10 current error",
            "evaluations": evaluations,
            "optimizer_success": bool(opt.success),
            "note": "Fitted to reference data; agreement with this data is not independent validation.",
        }
        previous = getattr(device, "_calibration", None)
        if previous:
            rec["previous"] = copy.deepcopy(previous)

        output_root = Path(device.output_root)
        final, sims, _ = run(fitted, tmp / "final")

    # Commit fitted state to the caller's device.
    for attr in ("mesh", "config", "temperature_K", "deck", "params", "overrides"):
        setattr(device, attr, getattr(final, attr))
    if hasattr(final, "_builder"):
        device._builder = final._builder
    device._calibration = copy.deepcopy(rec)
    for sim in sims.values():
        sim.calibration = copy.deepcopy(rec)
        # Temporary calibration output files are gone; keep in-memory results.
        if sim.csv_path is not None:
            sim.csv_path = None
        if sim.fields_path is not None:
            sim.fields_path = None
        sim.output_dir = output_root
        sim.flow_run = None

    final_cmp = compare(sims, measurement, terminal=current)
    device.last_result = sims[curve_names[0]]

    # If a trial dropped saved field data from the temporary directory, rerun the
    # deck once into the user's output directory so plots and exports remain usable.
    if device.mesh is None and device.deck is not None:
        restored: dict[str, Any] = {}
        for n in curve_names:
            restored[n] = device.sweep(term, grids[n], fixed=fixed_by_curve[n], output_root=output_root)
        sims = restored
        final_cmp = compare(sims, measurement, terminal=current)
        device.last_result = sims[curve_names[0]]

    return CalibrationResult(
        device=device, initial=start, parameters=fitted,
        bounds={n: (specs[n][0], specs[n][1]) for n in names},
        initial_comparison=initial_cmp, comparison=final_cmp, simulations=sims,
        evaluations=evaluations, success=bool(opt.success), message=str(opt.message), record=rec,
    )
