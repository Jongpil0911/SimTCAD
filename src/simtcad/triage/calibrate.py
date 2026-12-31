"""Compare existing commercial TCAD .plt curves with SimTCAD results."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np


def read_plt(path: str | Path) -> dict[str, np.ndarray]:
    """Minimal DF-ISE text xyplot reader (dataset names -> columns)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    m = re.search(r"datasets\s*=\s*\[(.*?)\]", text, re.S)
    if not m:
        raise ValueError(f"{path}: datasets 선언 없음")
    names = re.findall(r'"([^"]*)"', m.group(1))
    start = re.search(r"Data\s*\{", text)
    if not start or not names:
        raise ValueError(f"{path}: Data 블록 없음")
    body = text[start.end():]
    end = body.find("}")
    if end >= 0:
        body = body[:end]
    vals = []
    for tok in body.split():
        try:
            vals.append(float(tok))
        except ValueError:
            break
    ncol = len(names)
    rows = len(vals) // ncol
    arr = np.asarray(vals[: rows * ncol], dtype=float).reshape(rows, ncol)
    out: dict[str, np.ndarray] = {}
    for i, nm in enumerate(names):
        key = nm
        k = 2
        while key in out:
            key = f"{nm}#{k}"
            k += 1
        out[key] = arr[:, i]
    return out


def _find_col(cols: dict[str, np.ndarray], electrode: str, kind: str) -> np.ndarray | None:
    want = f"{electrode} {kind}".lower()
    for k, v in cols.items():
        if k.lower() == want:
            return v
    for k, v in cols.items():
        if k.lower().startswith(electrode.lower() + " ") and kind.lower() in k.lower():
            return v
    return None


def _vth_cc(v: np.ndarray, i: np.ndarray, icrit: float) -> float:
    a = np.abs(i)
    order = np.argsort(v)
    v, a = v[order], a[order]
    idx = np.where(a >= icrit)[0]
    if len(idx) == 0 or idx[0] == 0:
        return float("nan")
    j = idx[0]
    if a[j] <= 0 or a[j - 1] <= 0:
        return float(v[j])
    la, lb = np.log10(a[j - 1]), np.log10(a[j])
    t = (np.log10(icrit) - la) / (lb - la) if lb != la else 0.0
    return float(v[j - 1] + t * (v[j] - v[j - 1]))


def _ss(v: np.ndarray, i: np.ndarray) -> float:
    a = np.abs(i)
    order = np.argsort(v)
    v, a = v[order], np.maximum(a[order], 1e-30)
    la = np.log10(a)
    # subthreshold: between 1e-4 and 1e-1 of max, rising part
    lo, hi = la.max() - 4, la.max() - 1.5
    mask = (la >= lo) & (la <= hi)
    if mask.sum() < 3:
        return float("nan")
    slope = np.polyfit(v[mask], la[mask], 1)[0]
    return float(abs(1.0 / slope) * 1e3) if slope != 0 else float("nan")


def compare(plt_path: str, sweep_electrode: str, current_electrode: str,
            v_ot: list[float], i_ot: list[float], device_type: str) -> dict[str, Any]:
    cols = read_plt(plt_path)
    v_s = _find_col(cols, sweep_electrode, "OuterVoltage")
    if v_s is None:
        v_s = _find_col(cols, sweep_electrode, "InnerVoltage")
    i_s = _find_col(cols, current_electrode, "TotalCurrent")
    if v_s is None or i_s is None:
        return {"ok": False, "reason": "plt에서 전압/전류 열을 찾지 못함", "columns": list(cols)[:12]}
    v_o = np.asarray(v_ot, float)
    i_o = np.abs(np.asarray(i_ot, float))
    i_s = np.abs(i_s)
    order = np.argsort(v_s)
    v_s, i_s = v_s[order], i_s[order]
    # restrict to the overlapping bias window
    lo, hi = max(v_s.min(), v_o.min()), min(v_s.max(), v_o.max())
    mask = (v_o >= lo - 1e-12) & (v_o <= hi + 1e-12)
    if mask.sum() < 3:
        return {"ok": False, "reason": "겹치는 바이어스 구간이 없음"}
    ls = np.interp(v_o[mask], v_s, np.log10(np.maximum(i_s, 1e-30)))
    lo_ = np.log10(np.maximum(i_o[mask], 1e-30))
    log_rms = float(np.sqrt(np.mean((ls - lo_) ** 2)))
    res: dict[str, Any] = {"ok": True, "log_rms_dec": log_rms, "points": int(mask.sum())}
    if device_type != "pn_diode":
        icrit = 1e-7
        res["vth_reference_V"] = _vth_cc(v_s, i_s, icrit)
        res["vth_simtcad_V"] = _vth_cc(v_o, i_o, icrit)
        res["dvth_mV"] = (res["vth_simtcad_V"] - res["vth_reference_V"]) * 1e3
        res["ss_reference_mV_dec"] = _ss(v_s, i_s)
        res["ss_simtcad_mV_dec"] = _ss(v_o, i_o)
        res["ion_ratio"] = float(i_o[-1] / i_s[-1]) if i_s[-1] > 0 else float("nan")
        res["ioff_ratio"] = float(i_o[0] / i_s[0]) if i_s[0] > 0 else float("nan")
    good = log_rms < 0.3 and (device_type == "pn_diode" or not np.isfinite(res.get("dvth_mV", 0)) or abs(res["dvth_mV"]) < 100)
    fair = log_rms < 0.7
    res["confidence"] = "high" if good else ("medium" if fair else "low")
    return res
