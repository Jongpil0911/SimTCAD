"""BSIM4 (level=54) compact-model card, ngspice evaluator, and least-squares fitter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.optimize import least_squares

from simtcad.dtco.ngspice import run_ngspice_batch
from simtcad.dtco.tcad_extract import MOSFETDataset


# Order of fitted BSIM4 parameters
FITTED_PARAM_NAMES: tuple[str, ...] = (
    "vth0",
    "k1",
    "u0",
    "ua",
    "vsat",
    "rdsw",
    "nfactor",
    "eta0",
    "pclm",
)

PARAM_DOCS: dict[str, tuple[str, str]] = {
    "toxe": ("m", "Electrical gate oxide thickness (fixed from TCAD structure)"),
    "ndep": ("cm^-3", "Channel doping concentration (fixed from TCAD structure)"),
    "vth0": ("V", "Long-channel threshold voltage at Vbs = 0"),
    "k1": ("V^0.5", "First-order body-effect coefficient"),
    "u0": ("m^2/(V*s)", "Low-field carrier mobility"),
    "ua": ("m/V", "First-order vertical-field mobility degradation"),
    "vsat": ("m/s", "Carrier saturation velocity"),
    "rdsw": ("Ohm*um", "Parasitic source/drain resistance per unit width"),
    "nfactor": ("-", "Subthreshold swing factor"),
    "eta0": ("-", "DIBL coefficient in subthreshold region"),
    "pclm": ("-", "Channel-length modulation parameter"),
}


@dataclass
class BSIM4ModelCard:
    """Compact BSIM4 (level=54) SPICE model card."""

    name: str
    polarity: Literal["nmos", "pmos"]
    version: str = "4.8.2"
    toxe: float = 1.5e-8
    ndep: float = 1.0e17
    epsrox: float = 3.9
    vth0: float = 0.62
    k1: float = 0.79
    u0: float = 0.055
    ua: float = 1.0e-9
    vsat: float = 1.0e5
    rdsw: float = 200.0
    nfactor: float = 1.0
    eta0: float = 0.05
    pclm: float = 1.0
    cgso: float = 0.0
    cgdo: float = 0.0
    cgbo: float = 0.0
    # Junction capacitance (defaults 0 keep the ideal-contact model of the first DTCO step)
    cj: float = 0.0
    mj: float = 0.5
    pb: float = 1.0
    cjsw: float = 0.0
    mjsw: float = 0.33
    pbsw: float = 1.0
    parasitics: bool = False

    def to_spice(self) -> str:
        """Format as an ngspice-compatible BSIM4 level=54 .model card."""
        lines = [
            f"* SimTCAD DTCO fitted BSIM4 ({self.polarity.upper()}) compact model",
            f".model {self.name} {self.polarity} level=54 version={self.version}",
            f"+ mobmod=0 capmod=2 epsrox={self.epsrox:.4g}",
            f"+ toxe={self.toxe:.6e} toxp={self.toxe:.6e} toxm={self.toxe:.6e} dtox=0",
            f"+ ndep={self.ndep:.6e}",
            f"+ vth0={self.vth0:.6g} k1={self.k1:.6g} nfactor={self.nfactor:.6g} eta0={self.eta0:.6g}",
            f"+ u0={self.u0:.6g} ua={self.ua:.6e} ub=0 uc=0 vsat={self.vsat:.6e}",
            f"+ rdsw={self.rdsw:.6g} pclm={self.pclm:.6g}",
            f"+ cgso={self.cgso:.6e} cgdo={self.cgdo:.6e} cgbo={self.cgbo:.6e}",
        ]
        if self.parasitics:
            lines.append(
                # ngspice BSIM4 uses source/drain-specific names (cjs/cjd, ...), not cj.
                f"+ cjs={self.cj:.6e} cjd={self.cj:.6e} mjs={self.mj:.6g} mjd={self.mj:.6g}"
                f" pbs={self.pb:.6g} pbd={self.pb:.6g}"
                f" cjsws={self.cjsw:.6e} cjswd={self.cjsw:.6e} mjsws={self.mjsw:.6g} mjswd={self.mjsw:.6g}"
                f" pbsws={self.pbsw:.6g} pbswd={self.pbsw:.6g}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".json":
            p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        else:
            p.write_text(self.to_spice() + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "BSIM4ModelCard":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class BSIM4EvalResult:
    """BSIM4 I-V (and optional C-V) curves evaluated on a MOSFETDataset grid."""

    id_vg_low_A_per_cm: np.ndarray
    id_vg_high_A_per_cm: np.ndarray
    id_vd_A_per_cm: list[np.ndarray]
    cv_cgg_F_per_cm: np.ndarray | None = None


@dataclass
class BSIM4FitResult:
    """Summary of BSIM4 least-squares fitting against 2D SimTCAD data."""

    model: BSIM4ModelCard
    eval_result: BSIM4EvalResult
    rms_log10_id: float
    rms_linear_id_A_per_cm: float
    rms_rel_id_pct: float
    rms_log10_idvg_low: float
    rms_log10_idvg_high: float
    rms_rel_idvd_pct: float
    cv_rms_rel_pct: float | None
    n_evals: int
    success: bool
    message: str

    def summary_dict(self) -> dict[str, Any]:
        return {
            "polarity": self.model.polarity,
            "model_name": self.model.name,
            "params": self.model.to_dict(),
            "rms_log10_id_dec": self.rms_log10_id,
            "rms_linear_id_A_per_cm": self.rms_linear_id_A_per_cm,
            "rms_rel_id_pct": self.rms_rel_id_pct,
            "rms_log10_idvg_low_dec": self.rms_log10_idvg_low,
            "rms_log10_idvg_high_dec": self.rms_log10_idvg_high,
            "rms_rel_idvd_pct": self.rms_rel_idvd_pct,
            "cv_rms_rel_pct": self.cv_rms_rel_pct,
            "n_evals": self.n_evals,
            "success": self.success,
            "message": self.message,
        }


def _uniform_step(vals: list[float]) -> tuple[float, float, float]:
    v0 = float(vals[0])
    v1 = float(vals[-1])
    if len(vals) < 2:
        return v0, v1, 0.1
    dv = (v1 - v0) / (len(vals) - 1)
    return v0, v1, dv


def eval_bsim4_iv(
    model: BSIM4ModelCard,
    dataset: MOSFETDataset,
    *,
    W_m: float = 10.0e-6,
    timeout_s: float = 30.0,
) -> BSIM4EvalResult:
    """Evaluate BSIM4 model card in ngspice on all I-V sweeps of dataset.

    Explicitly scales ngspice total drain current [A] back to 2D per-width
    current [A/cm] via:
        I_d [A/cm] = I_d [A] / (W_m * 100 cm/m)
    """
    L_m = dataset.L_gate_um * 1.0e-6
    W_cm = W_m * 100.0
    temp_c = dataset.T_K - 273.15

    vg_l0, vg_l1, dvg_l = _uniform_step(dataset.id_vg_low_vd["vg"])
    vd_low = float(dataset.id_vg_low_vd["vd"])

    vg_h0, vg_h1, dvg_h = _uniform_step(dataset.id_vg_high_vd["vg"])
    vd_high = float(dataset.id_vg_high_vd["vd"])

    ctrl_lines = [
        "set wr_singlescale",
        "set wr_vecnames",
        f"alter Vd = {vd_low:.8g}",
        f"dc Vg {vg_l0:.8g} {vg_l1:.8g} {dvg_l:.8g}",
        "wrdata idvg_low.dat -i(Vd)",
        f"alter Vd = {vd_high:.8g}",
        f"dc Vg {vg_h0:.8g} {vg_h1:.8g} {dvg_h:.8g}",
        "wrdata idvg_high.dat -i(Vd)",
    ]
    out_files = ["idvg_low.dat", "idvg_high.dat"]

    for idx, blk in enumerate(dataset.id_vd_curves):
        vg_k = float(blk["vg"])
        vd0, vd1, dvd = _uniform_step(blk["vd"])
        fname = f"idvd_{idx}.dat"
        out_files.append(fname)
        ctrl_lines.extend([
            f"alter Vg = {vg_k:.8g}",
            f"dc Vd {vd0:.8g} {vd1:.8g} {dvd:.8g}",
            f"wrdata {fname} -i(Vd)",
        ])
    ctrl_lines.append("quit")

    netlist = "\n".join([
        "* SimTCAD DTCO BSIM4 I-V evaluation",
        f".temp {temp_c:.4f}",
        model.to_spice(),
        f"M1 d g 0 0 {model.name} W={W_m:.6e} L={L_m:.6e}",
        "Vd d 0 0",
        "Vg g 0 0",
        ".control",
        *ctrl_lines,
        ".endc",
        ".end",
    ])

    run = run_ngspice_batch(netlist, output_files=out_files, timeout_s=timeout_s)
    if run.returncode != 0:
        raise RuntimeError(f"ngspice failed (rc={run.returncode}): {run.stderr[:400]}")

    def _interp_curve(arr: np.ndarray, target_x: list[float]) -> np.ndarray:
        if arr.size == 0 or arr.shape[1] < 2:
            raise RuntimeError("Empty ngspice wrdata output")
        xs = arr[:, 0]
        ys = arr[:, 1] / W_cm
        # Ensure ascending order for np.interp
        if xs[0] > xs[-1]:
            xs = xs[::-1]
            ys = ys[::-1]
        return np.interp(np.asarray(target_x, dtype=np.float64), xs, ys)

    id_low = _interp_curve(run.data["idvg_low.dat"], dataset.id_vg_low_vd["vg"])
    id_high = _interp_curve(run.data["idvg_high.dat"], dataset.id_vg_high_vd["vg"])
    id_vd_list = [
        _interp_curve(run.data[f"idvd_{idx}.dat"], blk["vd"])
        for idx, blk in enumerate(dataset.id_vd_curves)
    ]

    return BSIM4EvalResult(
        id_vg_low_A_per_cm=id_low,
        id_vg_high_A_per_cm=id_high,
        id_vd_A_per_cm=id_vd_list,
    )


def eval_bsim4_cv(
    model: BSIM4ModelCard,
    dataset: MOSFETDataset,
    *,
    W_m: float = 10.0e-6,
    timeout_s: float = 30.0,
) -> np.ndarray:
    """Evaluate BSIM4 small-signal gate capacitance Cgg(Vg) [F/cm] via ngspice AC analysis."""
    if not dataset.cv_curve:
        raise ValueError("dataset has no cv_curve")
    L_m = dataset.L_gate_um * 1.0e-6
    W_cm = W_m * 100.0
    temp_c = dataset.T_K - 273.15
    vgs = [float(x) for x in dataset.cv_curve["vg"]]
    freq_hz = float(dataset.cv_curve["freq_hz"])
    omega = 2.0 * math.pi * freq_hz

    ctrl_lines = ["echo > cv.dat"]
    for vg in vgs:
        ctrl_lines.extend([
            f"alter Vg = {vg:.8g}",
            f"ac lin 1 {freq_hz:.8g} {freq_hz:.8g}",
            f"let cgg_val = imag(-i(Vg)) / {omega:.12e}",
            f"echo {vg:.8g} $&cgg_val >> cv.dat",
        ])
    ctrl_lines.append("quit")

    netlist = "\n".join([
        "* SimTCAD DTCO BSIM4 AC C-V evaluation",
        f".temp {temp_c:.4f}",
        model.to_spice(),
        f"M1 d g 0 0 {model.name} W={W_m:.6e} L={L_m:.6e}",
        "Vd d 0 0",
        "Vg g 0 dc 0 ac 1",
        ".control",
        *ctrl_lines,
        ".endc",
        ".end",
    ])

    run = run_ngspice_batch(netlist, output_files=["cv.dat"], timeout_s=timeout_s)
    if run.returncode != 0:
        raise RuntimeError(f"ngspice AC C-V failed (rc={run.returncode}): {run.stderr[:400]}")
    arr = run.data["cv.dat"]
    if arr.size == 0 or arr.shape[1] < 2:
        raise RuntimeError("Empty ngspice AC C-V output")
    return arr[:, 1] / W_cm


def _default_initial_and_bounds(
    dataset: MOSFETDataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (x0, lb, ub, scale) in physical units for FITTED_PARAM_NAMES."""
    is_n = dataset.polarity == "nmos"
    if is_n:
        # [vth0, k1, u0, ua, vsat, rdsw, nfactor, eta0, pclm]
        x0 = np.array([0.62, 0.79, 0.055, 5.0e-10, 1.0e5, 150.0, 1.0, 0.02, 1.0])
        lb = np.array([0.10, 0.20, 0.005, -2.0e-9, 3.0e4, 0.0, 0.0, 0.0, 0.05])
        ub = np.array([1.50, 2.00, 0.160, 1.0e-8, 3.0e5, 3000.0, 3.0, 0.50, 10.0])
    else:
        x0 = np.array([-0.62, 0.79, 0.025, 5.0e-10, 1.0e5, 250.0, 1.0, 0.02, 1.0])
        lb = np.array([-1.50, 0.20, 0.002, -2.0e-9, 3.0e4, 0.0, 0.0, 0.0, 0.05])
        ub = np.array([-0.10, 2.00, 0.080, 1.0e-8, 3.0e5, 5000.0, 3.0, 0.50, 10.0])
    scale = np.array([0.5, 0.5, 0.03, 1.0e-9, 5.0e4, 200.0, 0.5, 0.05, 1.0])
    return x0, lb, ub, scale


def _vector_to_model(
    x: np.ndarray,
    dataset: MOSFETDataset,
    model_name: str,
) -> BSIM4ModelCard:
    return BSIM4ModelCard(
        name=model_name,
        polarity=dataset.polarity,
        toxe=dataset.t_ox_nm * 1.0e-9,
        ndep=dataset.N_sub_cm3,
        vth0=float(x[0]),
        k1=float(x[1]),
        u0=float(x[2]),
        ua=float(x[3]),
        vsat=float(x[4]),
        rdsw=float(x[5]),
        nfactor=float(x[6]),
        eta0=float(x[7]),
        pclm=float(x[8]),
    )


def fit_bsim4(
    dataset: MOSFETDataset,
    *,
    model_name: str | None = None,
    W_m: float = 10.0e-6,
    log_floor_A_per_cm: float = 1.0e-10,
    max_nfev: int = 80,
    evaluate_cv: bool = True,
) -> BSIM4FitResult:
    """Fit a BSIM4 level=54 model card to 2D SimTCAD I-V data using scipy least_squares."""
    if model_name is None:
        model_name = "nch_simtcad" if dataset.polarity == "nmos" else "pch_simtcad"

    t_low = np.abs(np.asarray(dataset.id_vg_low_vd["id_A_per_cm"], dtype=np.float64))
    t_high = np.abs(np.asarray(dataset.id_vg_high_vd["id_A_per_cm"], dtype=np.float64))
    t_idvd = [np.abs(np.asarray(b["id_A_per_cm"], dtype=np.float64)) for b in dataset.id_vd_curves]

    imax_low = float(np.max(t_low))
    imax_high = float(np.max(t_high))
    imax_idvd = float(max(np.max(a) for a in t_idvd)) if t_idvd else imax_high

    mask_low_log = t_low > log_floor_A_per_cm
    mask_high_log = t_high > log_floor_A_per_cm

    x0, lb, ub, scale = _default_initial_and_bounds(dataset)
    eval_count = 0

    def _residuals(x: np.ndarray) -> np.ndarray:
        nonlocal eval_count
        eval_count += 1
        card = _vector_to_model(x, dataset, model_name)
        try:
            ev = eval_bsim4_iv(card, dataset, W_m=W_m, timeout_s=5.0)
        except Exception:
            n_res = (
                int(np.sum(mask_low_log))
                + int(np.sum(mask_high_log))
                + len(t_low)
                + len(t_high)
                + sum(len(a) for a in t_idvd)
            )
            return np.full(n_res, 1e3, dtype=np.float64)
        m_low = np.abs(ev.id_vg_low_A_per_cm)
        m_high = np.abs(ev.id_vg_high_A_per_cm)
        m_idvd = [np.abs(a) for a in ev.id_vd_A_per_cm]

        res_parts: list[np.ndarray] = []
        # Log10(Id) residuals for subthreshold + transition accuracy
        if np.any(mask_low_log):
            r_ll = np.log10(np.maximum(m_low[mask_low_log], 1e-20)) - np.log10(t_low[mask_low_log])
            res_parts.append(1.0 * r_ll)
        if np.any(mask_high_log):
            r_lh = np.log10(np.maximum(m_high[mask_high_log], 1e-20)) - np.log10(t_high[mask_high_log])
            res_parts.append(1.0 * r_lh)

        # Normalized linear Id residuals for on-state and saturation accuracy
        res_parts.append(3.0 * (m_low - t_low) / max(imax_low, 1e-12))
        res_parts.append(3.0 * (m_high - t_high) / max(imax_high, 1e-12))
        for ma, ta in zip(m_idvd, t_idvd):
            res_parts.append(2.5 * (ma - ta) / max(imax_idvd, 1e-12))

        return np.concatenate(res_parts)

    opt = least_squares(
        _residuals,
        x0,
        bounds=(lb, ub),
        x_scale=scale,
        method="trf",
        diff_step=1.0e-3,
        ftol=1.0e-5,
        xtol=1.0e-5,
        max_nfev=max_nfev,
    )

    best_card = _vector_to_model(opt.x, dataset, model_name)
    ev = eval_bsim4_iv(best_card, dataset, W_m=W_m)

    m_low = np.abs(ev.id_vg_low_A_per_cm)
    m_high = np.abs(ev.id_vg_high_A_per_cm)
    m_idvd = [np.abs(a) for a in ev.id_vd_A_per_cm]

    # Compute clean error metrics
    log_err_low = np.log10(np.maximum(m_low[mask_low_log], 1e-20)) - np.log10(t_low[mask_low_log])
    log_err_high = np.log10(np.maximum(m_high[mask_high_log], 1e-20)) - np.log10(t_high[mask_high_log])
    rms_log_low = float(np.sqrt(np.mean(log_err_low ** 2))) if log_err_low.size else 0.0
    rms_log_high = float(np.sqrt(np.mean(log_err_high ** 2))) if log_err_high.size else 0.0
    all_log = np.concatenate([log_err_low, log_err_high])
    rms_log_all = float(np.sqrt(np.mean(all_log ** 2))) if all_log.size else 0.0

    # Linear RMS error across all Id-Vg + Id-Vd points
    all_m_lin = np.concatenate([m_low, m_high, *m_idvd])
    all_t_lin = np.concatenate([t_low, t_high, *t_idvd])
    rms_lin = float(np.sqrt(np.mean((all_m_lin - all_t_lin) ** 2)))
    rms_rel_pct = float(100.0 * rms_lin / max(imax_idvd, 1e-12))

    # Id-Vd specific relative RMS
    if t_idvd:
        all_m_vd = np.concatenate(m_idvd)
        all_t_vd = np.concatenate(t_idvd)
        rms_rel_idvd_pct = float(100.0 * np.sqrt(np.mean((all_m_vd - all_t_vd) ** 2)) / max(imax_idvd, 1e-12))
    else:
        rms_rel_idvd_pct = 0.0

    cv_rms_rel_pct: float | None = None
    if evaluate_cv and dataset.cv_curve:
        cgg_bsim = eval_bsim4_cv(best_card, dataset, W_m=W_m)
        ev.cv_cgg_F_per_cm = cgg_bsim
        cgg_tcad = np.asarray(dataset.cv_curve["cgg_F_per_cm"], dtype=np.float64)
        cv_rms_rel_pct = float(100.0 * np.sqrt(np.mean((cgg_bsim - cgg_tcad) ** 2)) / max(float(np.max(cgg_tcad)), 1e-20))

    return BSIM4FitResult(
        model=best_card,
        eval_result=ev,
        rms_log10_id=rms_log_all,
        rms_linear_id_A_per_cm=rms_lin,
        rms_rel_id_pct=rms_rel_pct,
        rms_log10_idvg_low=rms_log_low,
        rms_log10_idvg_high=rms_log_high,
        rms_rel_idvd_pct=rms_rel_idvd_pct,
        cv_rms_rel_pct=cv_rms_rel_pct,
        n_evals=eval_count,
        success=bool(opt.success),
        message=str(opt.message),
    )
