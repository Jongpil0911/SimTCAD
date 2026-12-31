"""Time-domain independent source waveforms for mixed-mode circuit simulation.

Supports DC, PULSE, PWL (piecewise linear), and SIN sources with breakpoint
reporting for accurate transient time-stepping across sharp transitions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, Sequence


class CircuitWaveform(Protocol):
    """Protocol for voltage/current source waveforms."""

    def __call__(self, t: float) -> float: ...

    def dc_value(self) -> float: ...

    def breakpoints(self, t_start: float, t_end: float) -> list[float]: ...


@dataclass(frozen=True)
class DCWaveform:
    """Constant DC source value."""

    value: float

    def __call__(self, t: float) -> float:
        return float(self.value)

    def dc_value(self) -> float:
        return float(self.value)

    def breakpoints(self, t_start: float, t_end: float) -> list[float]:
        return []


@dataclass(frozen=True)
class PulseWaveform:
    """SPICE-compatible periodic or single-shot PULSE waveform.

    Parameters match standard SPICE PULSE(v1 v2 td tr tf pw per):
      - v1: initial value
      - v2: pulsed value
      - td: delay time [s]
      - tr: rise time [s]
      - tf: fall time [s]
      - pw: pulse width [s]
      - per: period [s] (<= 0 or None means single-shot)
    """

    v1: float
    v2: float
    td: float = 0.0
    tr: float = 1e-12
    tf: float = 1e-12
    pw: float = 1e-9
    per: float = 0.0

    def dc_value(self) -> float:
        return float(self.v1)

    def __call__(self, t: float) -> float:
        if t <= self.td:
            return float(self.v1)
        tau = t - self.td
        if self.per > 0.0:
            tau = tau % self.per
        if self.tr > 0.0 and tau < self.tr:
            return float(self.v1 + (self.v2 - self.v1) * (tau / self.tr))
        if tau <= self.tr + self.pw:
            return float(self.v2)
        t_fall_end = self.tr + self.pw + self.tf
        if self.tf > 0.0 and tau < t_fall_end:
            return float(self.v2 + (self.v1 - self.v2) * ((tau - self.tr - self.pw) / self.tf))
        return float(self.v1)

    def breakpoints(self, t_start: float, t_end: float) -> list[float]:
        pts: list[float] = []
        if self.per > 0.0:
            k_min = max(0, int(math.floor((t_start - self.td) / self.per)))
            k_max = int(math.ceil((t_end - self.td) / self.per)) + 1
            for k in range(k_min, min(k_max, k_min + 2000)):
                base = self.td + k * self.per
                for offset in (0.0, self.tr, self.tr + self.pw, self.tr + self.pw + self.tf):
                    tp = base + offset
                    if t_start < tp < t_end:
                        pts.append(tp)
        else:
            for offset in (0.0, self.tr, self.tr + self.pw, self.tr + self.pw + self.tf):
                tp = self.td + offset
                if t_start < tp < t_end:
                    pts.append(tp)
        return sorted(set(pts))


@dataclass(frozen=True)
class PWLWaveform:
    """Piecewise-linear waveform defined by (time, value) pairs."""

    points: tuple[tuple[float, float], ...]

    def __init__(self, points: Sequence[tuple[float, float]]):
        if not points:
            raise ValueError("PWLWaveform requires at least one (time, value) point")
        pts = tuple(sorted(((float(t), float(v)) for t, v in points), key=lambda p: p[0]))
        object.__setattr__(self, "points", pts)

    def dc_value(self) -> float:
        return self(0.0)

    def __call__(self, t: float) -> float:
        pts = self.points
        if t <= pts[0][0]:
            return pts[0][1]
        if t >= pts[-1][0]:
            return pts[-1][1]
        for i in range(len(pts) - 1):
            t0, v0 = pts[i]
            t1, v1 = pts[i + 1]
            if t0 <= t <= t1:
                if t1 == t0:
                    return v1
                return v0 + (v1 - v0) * ((t - t0) / (t1 - t0))
        return pts[-1][1]

    def breakpoints(self, t_start: float, t_end: float) -> list[float]:
        return [t for t, _ in self.points if t_start < t < t_end]


@dataclass(frozen=True)
class SinWaveform:
    """SPICE-compatible sinusoidal waveform: vo + va * exp(-theta*(t-td)) * sin(2*pi*freq*(t-td) + phi)."""

    vo: float
    va: float
    freq: float
    td: float = 0.0
    theta: float = 0.0
    phi_deg: float = 0.0

    def dc_value(self) -> float:
        return float(self.vo + self.va * math.sin(math.radians(self.phi_deg)))

    def __call__(self, t: float) -> float:
        phi = math.radians(self.phi_deg)
        if t <= self.td:
            return float(self.vo + self.va * math.sin(phi))
        tau = t - self.td
        env = math.exp(-self.theta * tau) if self.theta != 0.0 else 1.0
        return float(self.vo + self.va * env * math.sin(2.0 * math.pi * self.freq * tau + phi))

    def breakpoints(self, t_start: float, t_end: float) -> list[float]:
        if t_start < self.td < t_end:
            return [self.td]
        return []


def coerce_waveform(val: float | int | CircuitWaveform) -> CircuitWaveform:
    """Convert a scalar or waveform object to a CircuitWaveform."""
    if isinstance(val, (int, float)):
        return DCWaveform(float(val))
    return val
