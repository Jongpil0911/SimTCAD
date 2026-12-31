"""2D SimTCAD MOSFET I-V and AC C-V extraction for compact-model fitting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import json
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from simtcad.device.ac import ACSolver2D
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_mosfet_2d, build_pmos_2d


@dataclass
class MOSFETDataset:
    """Container for 2D TCAD MOSFET I-V and gate C-V data.

    All 2D TCAD currents are stored per unit gate width in A/cm and capacitances
    in F/cm. Use current_for_width() and cap_for_width() to scale explicitly
    to a physical device width W_m (in meters):
        I_d [A] = I_d_2d [A/cm] * (W_m * 100 cm/m)
        C_gg [F] = C_gg_2d [F/cm] * (W_m * 100 cm/m)
    """

    polarity: Literal["nmos", "pmos"]
    L_gate_um: float
    t_ox_nm: float
    N_sub_cm3: float
    N_sd_cm3: float
    workfunction_shift_V: float
    width_cm: float = 1.0
    T_K: float = 300.0
    mobility_model: str = "canali"
    id_vg_low_vd: dict[str, Any] = field(default_factory=dict)
    id_vg_high_vd: dict[str, Any] = field(default_factory=dict)
    id_vd_curves: list[dict[str, Any]] = field(default_factory=list)
    cv_curve: dict[str, Any] | None = None

    @staticmethod
    def current_for_width(id_A_per_cm: Sequence[float] | np.ndarray, W_m: float) -> np.ndarray:
        """Scale 2D per-width current [A/cm] explicitly to total current [A] for width W_m [m]."""
        return np.asarray(id_A_per_cm, dtype=np.float64) * (float(W_m) * 100.0)

    @staticmethod
    def cap_for_width(c_F_per_cm: Sequence[float] | np.ndarray, W_m: float) -> np.ndarray:
        """Scale 2D per-width capacitance [F/cm] explicitly to total capacitance [F] for width W_m [m]."""
        return np.asarray(c_F_per_cm, dtype=np.float64) * (float(W_m) * 100.0)

    def save(self, out_dir: str | Path) -> Path:
        """Export dataset as JSON and CSV files into out_dir."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / f"dataset_{self.polarity}.json"
        json_path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

        for tag, blk in [("idvg_low", self.id_vg_low_vd), ("idvg_high", self.id_vg_high_vd)]:
            if blk:
                with (out / f"{self.polarity}_{tag}.csv").open("w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["Vg_V", "Vd_V", "Id_A_per_cm"])
                    vd = float(blk["vd"])
                    for vg, idv in zip(blk["vg"], blk["id_A_per_cm"]):
                        w.writerow([f"{vg:.6g}", f"{vd:.6g}", f"{idv:.8e}"])

        if self.id_vd_curves:
            with (out / f"{self.polarity}_idvd.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["Vg_V", "Vd_V", "Id_A_per_cm"])
                for blk in self.id_vd_curves:
                    vg = float(blk["vg"])
                    for vd, idv in zip(blk["vd"], blk["id_A_per_cm"]):
                        w.writerow([f"{vg:.6g}", f"{vd:.6g}", f"{idv:.8e}"])

        if self.cv_curve:
            with (out / f"{self.polarity}_cv.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["Vg_V", "Vd_V", "freq_Hz", "Cgg_F_per_cm"])
                vd = float(self.cv_curve["vd"])
                f_hz = float(self.cv_curve["freq_hz"])
                for vg, cgg in zip(self.cv_curve["vg"], self.cv_curve["cgg_F_per_cm"]):
                    w.writerow([f"{vg:.6g}", f"{vd:.6g}", f"{f_hz:.6g}", f"{cgg:.8e}"])

        return json_path

    @classmethod
    def load(cls, path: str | Path, polarity: str | None = None) -> "MOSFETDataset":
        """Load a MOSFETDataset from a JSON file or a directory containing dataset_*.json."""
        p = Path(path)
        if p.is_dir():
            if polarity is not None:
                p = p / f"dataset_{polarity}.json"
            else:
                matches = sorted(p.glob("dataset_*.json"))
                if not matches:
                    raise FileNotFoundError(f"No dataset_*.json found in {p}")
                p = matches[0]
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls(**raw)


def simulate_mosfet_dataset(
    polarity: Literal["nmos", "pmos"] = "nmos",
    *,
    L_gate_um: float = 1.0,
    L_sd_um: float = 0.5,
    H_si_um: float = 0.8,
    t_ox_nm: float = 15.0,
    xj_um: float = 0.15,
    N_sub_cm3: float = 1.0e17,
    N_sd_cm3: float = 1.0e19,
    workfunction_shift_V: float | None = None,
    mobility_model: str = "canali",
    vdd: float = 1.8,
    vd_low: float = 0.05,
    n_vg: int = 19,
    n_vd: int = 19,
    idvd_vgs: Sequence[float] = (0.8, 1.0, 1.2, 1.5, 1.8),
    include_cv: bool = True,
    cv_freq_hz: float = 1.0e6,
    n_cv: int = 17,
    nx_ch: int = 28,
) -> MOSFETDataset:
    """Run 2D SimTCAD sweeps for a planar bulk NMOS or PMOS and return a MOSFETDataset.

    Default gate workfunctions represent dual-polysilicon CMOS:
      - NMOS: n+ poly gate (workfunction_shift = -0.56 V)
      - PMOS: p+ poly gate (workfunction_shift = +0.56 V)
    """
    sign = 1.0 if polarity == "nmos" else -1.0
    if workfunction_shift_V is None:
        workfunction_shift_V = -0.56 if polarity == "nmos" else +0.56

    if polarity == "nmos":
        mesh = build_mosfet_2d(
            L_gate_um=L_gate_um,
            L_sd_um=L_sd_um,
            H_si_um=H_si_um,
            t_ox_nm=t_ox_nm,
            xj_um=xj_um,
            Na_sub=N_sub_cm3,
            Nd_sd=N_sd_cm3,
            workfunction_shift=workfunction_shift_V,
            width_cm=1.0,
            nx_ch=nx_ch,
        )
    else:
        mesh = build_pmos_2d(
            L_gate_um=L_gate_um,
            L_sd_um=L_sd_um,
            H_si_um=H_si_um,
            t_ox_nm=t_ox_nm,
            xj_um=xj_um,
            Nd_sub=N_sub_cm3,
            Na_sd=N_sd_cm3,
            workfunction_shift=workfunction_shift_V,
            width_cm=1.0,
            nx_ch=nx_ch,
        )

    cfg = SolverConfig(
        mobility_model=mobility_model,
        enable_srh=True,
        enable_auger=False,
    )

    def _run_idvg(vd_abs: float) -> dict[str, Any]:
        solver = DeviceSolver2D(mesh, config=cfg)
        vd = sign * vd_abs
        vgs = sign * np.linspace(0.0, vdd, n_vg)
        if vd_abs > 0.2:
            for vstep in np.linspace(0.0, vd, 5)[1:]:
                solver.solve_bias({"source": 0.0, "bulk": 0.0, "drain": float(vstep), "gate": 0.0})
        ids: list[float] = []
        for vg in vgs:
            res = solver.solve_bias({"source": 0.0, "bulk": 0.0, "drain": float(vd), "gate": float(vg)})
            ids.append(float(res.currents["drain"]))
        return {
            "vd": float(vd),
            "vg": [float(x) for x in vgs],
            "id_A_per_cm": ids,
        }

    id_vg_low = _run_idvg(vd_low)
    id_vg_high = _run_idvg(vdd)

    id_vd_curves: list[dict[str, Any]] = []
    vds = sign * np.linspace(0.0, vdd, n_vd)
    for vg_abs in idvd_vgs:
        solver = DeviceSolver2D(mesh, config=cfg)
        vg = sign * float(vg_abs)
        for gstep in np.linspace(0.0, vg, 5)[1:]:
            solver.solve_bias({"source": 0.0, "bulk": 0.0, "drain": 0.0, "gate": float(gstep)})
        ids = []
        for vd in vds:
            res = solver.solve_bias({"source": 0.0, "bulk": 0.0, "drain": float(vd), "gate": float(vg)})
            ids.append(float(res.currents["drain"]))
        id_vd_curves.append({
            "vg": float(vg),
            "vd": [float(x) for x in vds],
            "id_A_per_cm": ids,
        })

    cv_curve: dict[str, Any] | None = None
    if include_cv:
        solver = DeviceSolver2D(mesh, config=cfg)
        ac = ACSolver2D(solver)
        vgs_cv = sign * np.linspace(-1.2, vdd, n_cv)
        for gstep in np.linspace(0.0, float(vgs_cv[0]), 4)[1:]:
            solver.solve_bias({"source": 0.0, "bulk": 0.0, "drain": 0.0, "gate": float(gstep)})
        cggs: list[float] = []
        for vg in vgs_cv:
            solver.solve_bias({"source": 0.0, "bulk": 0.0, "drain": 0.0, "gate": float(vg)})
            pt = ac.solve_frequency(freq_hz=cv_freq_hz)
            cggs.append(float(pt.c("gate", "gate")))
        cv_curve = {
            "vd": 0.0,
            "freq_hz": float(cv_freq_hz),
            "vg": [float(x) for x in vgs_cv],
            "cgg_F_per_cm": cggs,
        }

    return MOSFETDataset(
        polarity=polarity,
        L_gate_um=L_gate_um,
        t_ox_nm=t_ox_nm,
        N_sub_cm3=N_sub_cm3,
        N_sd_cm3=N_sd_cm3,
        workfunction_shift_V=float(workfunction_shift_V),
        width_cm=1.0,
        T_K=300.0,
        mobility_model=mobility_model,
        id_vg_low_vd=id_vg_low,
        id_vg_high_vd=id_vg_high,
        id_vd_curves=id_vd_curves,
        cv_curve=cv_curve,
    )
