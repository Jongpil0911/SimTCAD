"""Parasitic extraction for the DTCO flow: overlap/fringing, junction capacitance,
contact/series resistance and wire RC.

Units: 2D TCAD capacitances are per unit width [F/cm]; SPICE widths are in metres.
Every analytic reference used here is tagged analytic in the result dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
import math
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from simtcad.constants import EPS_0, K_B, Q_E, MaterialParams
from simtcad.device.ac import ACSolver2D
from simtcad.device.physics import caughey_thomas_mobility
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import Mesh2D, build_mosfet_2d, build_pmos_2d

T_K = 300.0
V_T = K_B * T_K / Q_E
EPS_OX = 3.9 * EPS_0
EPS_SI = 11.7 * EPS_0
NI_SI = 1.0e10


def _mesh(polarity: str, *, L_sd_um: float = 0.5, overlap_um: float = 0.0) -> Mesh2D:
    common = dict(L_gate_um=1.0, L_sd_um=L_sd_um, t_ox_nm=15.0,
                  workfunction_shift=-0.56 if polarity == "nmos" else 0.56)
    if polarity == "nmos":
        m = build_mosfet_2d(Na_sub=1e17, Nd_sd=1e19, **common)
    else:
        m = build_pmos_2d(Nd_sub=1e17, Na_sd=1e19, **common)
    if overlap_um <= 0.0:
        return m
    # Extend the box S/D doping laterally under the gate by overlap_um on each side.
    X, Y = np.meshgrid(m.x, m.y)
    H_si = m.y.max() - 15e-7
    depth = H_si - Y
    lov = overlap_um * 1e-4
    Lsd = L_sd_um * 1e-4
    Lg = 1.0e-4
    xj = 0.15e-4
    in_sd = ((X <= Lsd + lov + 1e-12) | (X >= Lsd + Lg - lov - 1e-12)) & (depth >= -1e-12) & (depth <= xj + 1e-12)
    sd = np.where(in_sd & (Y <= H_si + 1e-12), 1e19, 0.0)
    sub = np.where(Y <= H_si + 1e-12, 1e17, 0.0)
    sign = 1.0 if polarity == "nmos" else -1.0
    return Mesh2D(x=m.x, y=m.y, cell_region=m.cell_region, net_doping=sign * (sd - sub),
                  total_doping=sd + sub, contacts=m.contacts, width=m.width)


def _solver(mesh: Mesh2D) -> tuple[DeviceSolver2D, ACSolver2D]:
    s = DeviceSolver2D(mesh, config=SolverConfig(mobility_model="canali", enable_srh=True, enable_auger=False))
    return s, ACSolver2D(s)


def extract_overlap_cv(polarity: str = "nmos", overlap_um: float = 0.10, n_vg: int = 13) -> dict[str, Any]:
    """Gate-to-S/D capacitance Cgs(Vg) = -C(gate, source) at Vd = Vs = Vb = 0.

    In accumulation the channel is off, so Cgs is the overlap + fringing capacitance.
    """
    sgn = 1.0 if polarity == "nmos" else -1.0
    out: dict[str, Any] = {"polarity": polarity, "overlap_um": overlap_um}
    for tag, lov in (("no_overlap", 0.0), ("overlap", overlap_um)):
        s, ac = _solver(_mesh(polarity, overlap_um=lov))
        vgs = sgn * np.linspace(-3.0, 0.0, n_vg)
        cgs, cgd, cgg = [], [], []
        for vg in vgs:
            s.solve_bias({"source": 0.0, "drain": 0.0, "bulk": 0.0, "gate": float(vg)})
            pt = ac.solve_frequency(1e6)
            cgs.append(-pt.c("gate", "source"))
            cgd.append(-pt.c("gate", "drain"))
            cgg.append(pt.c("gate", "gate"))
        out[tag] = {"vg": [float(v) for v in vgs], "cgs_F_per_cm": cgs, "cgd_F_per_cm": cgd, "cgg_F_per_cm": cgg}
    cox = EPS_OX / (15e-7)  # F/cm^2
    c_plate = cox * overlap_um * 1e-4
    # BSIM4 default outer-fringing estimate uses a 0.4 um gate electrode thickness.
    cf_04 = (2.0 * EPS_OX / math.pi) * math.log(1.0 + 0.4e-4 / 15e-7)
    base = out["no_overlap"]["cgs_F_per_cm"][0]
    ov = out["overlap"]["cgs_F_per_cm"][0]
    out["analytic"] = {
        "tag": "analytic",
        "cox_F_per_cm2": cox,
        "c_plate_overlap_F_per_cm": c_plate,
        "c_outer_fringe_gate_0p4um_F_per_cm": cf_04,
        "tcad_fringing_no_overlap_F_per_cm": base,
        "tcad_overlap_increment_F_per_cm": ov - base,
        "increment_vs_plate_pct": 100.0 * ((ov - base) / c_plate - 1.0) if c_plate > 0 else None,
        "fringing_vs_outer_fringe_pct": 100.0 * (base / cf_04 - 1.0),
    }
    return out


def _junction_cv(polarity: str, L_sd_um: float, vrs: np.ndarray) -> np.ndarray:
    sgn = 1.0 if polarity == "nmos" else -1.0
    s, ac = _solver(_mesh(polarity, L_sd_um=L_sd_um))
    vals = []
    for vr in vrs:
        vs = sgn * float(vr)
        s.solve_bias({"source": vs, "drain": vs, "bulk": 0.0, "gate": sgn * (-2.0) + vs})
        pt = ac.solve_frequency(1e6)
        vals.append(-pt.c("source", "bulk"))
    return np.asarray(vals)


def _junc_model(vr: np.ndarray, c0: float, pb: float, m: float) -> np.ndarray:
    return c0 * (1.0 + vr / pb) ** (-m)


def _fit_junc_log(vr: np.ndarray, c: np.ndarray, m0: float) -> np.ndarray:
    """Fit C = C0 (1 + Vr/PB)^-M in log space (well scaled for fF-sized values)."""
    def f(v: np.ndarray, lc0: float, lpb: float, m: float) -> np.ndarray:
        return lc0 - m * np.log1p(v / np.exp(lpb))
    p, _ = curve_fit(f, vr, np.log(c), p0=[np.log(c[0]), np.log(0.9), m0])
    return np.array([np.exp(p[0]), np.exp(p[1]), p[2]])


def extract_junction_cv(polarity: str = "nmos", lsd_list: tuple[float, ...] = (0.5, 1.0, 2.0)) -> dict[str, Any]:
    """Separate S/D-body capacitance into area (CJ) and sidewall (CJSW) parts.

    C(L_sd) = CJ * L_sd + CJSW_eff, with CJSW_eff the per-width sidewall contribution
    of the gate-facing junction sidewall (the outer edge is the simulation boundary).
    """
    vrs = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])
    curves = {L: _junction_cv(polarity, L, vrs) for L in lsd_list}
    area = []
    side = []
    for k in range(vrs.size):
        y = np.array([curves[L][k] for L in lsd_list])
        x = np.array(lsd_list) * 1e-4
        a, b = np.polyfit(x, y, 1)
        area.append(a)
        side.append(b)
    area = np.asarray(area)
    side = np.asarray(side)
    pa, _ = curve_fit(_junc_model, vrs, area, p0=[area[0], 0.9, 0.5], bounds=([0, 0.3, 0.05], [np.inf, 2.0, 1.0]))
    ps = _fit_junc_log(vrs, np.abs(side), 0.33)
    na, nd = 1e17, 1e19
    neff = na * nd / (na + nd)
    vbi = V_T * math.log(na * nd / NI_SI**2)
    cj0 = math.sqrt(Q_E * EPS_SI * neff / (2.0 * vbi))
    fit_area = _junc_model(vrs, *pa)
    fit_side = _junc_model(vrs, *ps)
    return {
        "polarity": polarity,
        "vr": vrs.tolist(),
        "lsd_um": list(lsd_list),
        "c_sb_F_per_cm": {str(L): curves[L].tolist() for L in lsd_list},
        "area_F_per_cm2": area.tolist(),
        "sidewall_F_per_cm": side.tolist(),
        "cj_F_per_m2": float(pa[0]) * 1e4,
        "pb_V": float(pa[1]),
        "mj": float(pa[2]),
        "cjsw_F_per_m": float(ps[0]) * 1e2,
        "pbsw_V": float(ps[1]),
        "mjsw": float(ps[2]),
        "area_fit_rms_pct": float(100.0 * np.sqrt(np.mean(((fit_area - area) / area) ** 2))),
        "sidewall_fit_rms_pct": float(100.0 * np.sqrt(np.mean(((fit_side - np.abs(side)) / side) ** 2))),
        "analytic": {
            "tag": "analytic",
            "vbi_V": vbi,
            "cj0_F_per_cm2": cj0,
            "cj0_F_per_m2": cj0 * 1e4,
            "tcad_area_v0_F_per_cm2": float(area[0]),
            "err_pct": 100.0 * (float(area[0]) / cj0 - 1.0),
            "mj_abrupt": 0.5,
        },
    }


@dataclass
class ResistanceSpec:
    """Contact and sheet resistance inputs (analytic transmission-line model)."""

    rho_c_ohm_cm2: float = 1.0e-7
    contact_len_um: float = 0.30
    sd_len_um: float = 0.50
    xj_um: float = 0.15
    n_sd_cm3: float = 1.0e19


def sheet_resistance(polarity: str, spec: ResistanceSpec) -> float:
    """Rsh [ohm/sq] of the box S/D layer from the Caughey-Thomas bulk mobility (analytic)."""
    mu_n, mu_p = caughey_thomas_mobility(np.array([spec.n_sd_cm3]), MaterialParams())
    mu = float(mu_n[0]) if polarity == "nmos" else float(mu_p[0])
    return 1.0 / (Q_E * mu * spec.n_sd_cm3 * spec.xj_um * 1e-4)


def contact_resistance_tlm(polarity: str, spec: ResistanceSpec | None = None) -> dict[str, Any]:
    """Per-width series resistance of one S/D terminal from the transmission-line model.

    R_c = (sqrt(rho_c Rsh) / W) coth(L_c / L_T),  L_T = sqrt(rho_c / Rsh)
    plus the sheet resistance of the diffusion between contact edge and gate edge.
    """
    spec = spec or ResistanceSpec()
    rsh = sheet_resistance(polarity, spec)
    lt_cm = math.sqrt(spec.rho_c_ohm_cm2 / rsh)
    lc_cm = spec.contact_len_um * 1e-4
    rc_ohm_cm = math.sqrt(spec.rho_c_ohm_cm2 * rsh) / math.tanh(lc_cm / lt_cm)
    l_ext_cm = (spec.sd_len_um - spec.contact_len_um) * 1e-4
    rext_ohm_cm = rsh * l_ext_cm
    total = rc_ohm_cm + rext_ohm_cm
    return {
        "tag": "analytic",
        "polarity": polarity,
        "rho_c_ohm_cm2": spec.rho_c_ohm_cm2,
        "rsh_ohm_sq": rsh,
        "lt_um": lt_cm * 1e4,
        "contact_len_um": spec.contact_len_um,
        "rc_ohm_um": rc_ohm_cm * 1e4,
        "rext_ohm_um": rext_ohm_cm * 1e4,
        "r_side_ohm_um": total * 1e4,
        "rdsw_ohm_um": 2.0 * total * 1e4,
    }


def add_series_resistance(dataset: Any, r_side_ohm_um: float) -> Any:
    """Return a copy of a MOSFETDataset with lumped Rs = Rd added at the terminals.

    Vgs_ext = Vgs_int + Id Rs, Vds_ext = Vds_int + Id (Rs + Rd). The intrinsic curves
    are interpolated to map external terminal voltages onto the stored grid.
    """
    ds = copy.deepcopy(dataset)
    rs = r_side_ohm_um * 1e-4  # ohm*cm: R[ohm] * W[cm] for W = 1 cm = 1e4 um; Id in A/cm -> volts

    def remap(v: np.ndarray, i: np.ndarray, r: float) -> np.ndarray:
        v_ext = v + i * r
        order = np.argsort(v_ext)
        return np.interp(v, v_ext[order], i[order])

    for blk in (ds.id_vg_low_vd, ds.id_vg_high_vd):
        blk["id_A_per_cm"] = remap(np.asarray(blk["vg"], float), np.asarray(blk["id_A_per_cm"], float), rs).tolist()
    for blk in ds.id_vd_curves:
        blk["id_A_per_cm"] = remap(np.asarray(blk["vd"], float), np.asarray(blk["id_A_per_cm"], float), 2.0 * rs).tolist()
    return ds


def _bsim_cgs(card: Any, vgs: list[float], w_m: float = 10e-6) -> np.ndarray:
    """BSIM4 gate-to-source capacitance per unit width [F/cm] at Vd = Vs = Vb = 0."""
    from simtcad.dtco.ngspice import run_ngspice_batch

    w = 2.0 * np.pi * 1e6
    lines = ["echo > cv.dat"]
    for vg in vgs:
        lines += [f"alter Vg = {vg:.6g}", "ac lin 1 1e6 1e6",
                  f"let cgs = imag(i(Vs))/{w:.8e}", f"echo {vg:.6g} $&cgs >> cv.dat"]
    net = "\n".join(["* cv", card.to_spice(), f"M1 d g s b {card.name} W={w_m} L=1u",
                      "Vd d 0 0", "Vs s 0 0", "Vb b 0 0", "Vg g 0 dc 0 ac 1",
                      ".control", *lines, "quit", ".endc", ".end"])
    r = run_ngspice_batch(net, ["cv.dat"])
    return np.abs(r.data["cv.dat"][:, 1]) / (w_m * 100.0)


def refit_rdsw(polarity: str, models_dir: Any, r_side_ohm_um: float) -> dict[str, Any]:
    """Refit RDSW alone (other parameters fixed) to the TCAD I-V with lumped Rs = Rd."""
    from pathlib import Path
    from scipy.optimize import minimize_scalar
    from simtcad.dtco.bsim4 import BSIM4ModelCard, eval_bsim4_iv
    from simtcad.dtco.tcad_extract import MOSFETDataset

    models_dir = Path(models_dir)
    ds = MOSFETDataset.load(models_dir, polarity)
    base = BSIM4ModelCard.from_json(models_dir / f"{polarity}_bsim4.json")
    dsr = add_series_resistance(ds, r_side_ohm_um)
    target = np.concatenate(
        [np.abs(dsr.id_vg_low_vd["id_A_per_cm"]), np.abs(dsr.id_vg_high_vd["id_A_per_cm"])]
        + [np.abs(b["id_A_per_cm"]) for b in dsr.id_vd_curves]
    )
    imax = float(target.max())

    def err(rd: float) -> float:
        c = copy.deepcopy(base)
        c.rdsw = float(rd)
        ev = eval_bsim4_iv(c, dsr)
        m = np.concatenate(
            [np.abs(ev.id_vg_low_A_per_cm), np.abs(ev.id_vg_high_A_per_cm)]
            + [np.abs(a) for a in ev.id_vd_A_per_cm]
        )
        return 100.0 * float(np.sqrt(np.mean((m - target) ** 2))) / imax

    opt = minimize_scalar(err, bounds=(0.0, 1500.0), method="bounded", options={"xatol": 2.0})
    return {"rdsw_fit_ohm_um": float(opt.x), "rms_fit_pct": float(opt.fun),
            "rms_rdsw0_pct": err(0.0)}


def extract_parasitics(models_dir: Any, *, overlap_um: float = 0.10, rho_c: float = 1.0e-7,
                       extract_vg_abs: float = 2.0) -> dict[str, Any]:
    """Extract overlap, junction and series-resistance parasitics and write parasitic cards."""
    import json
    from pathlib import Path
    from simtcad.dtco.bsim4 import BSIM4ModelCard
    from simtcad.dtco.parasitics_circuit import apply_parasitics

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    for pol in ("nmos", "pmos"):
        o = extract_overlap_cv(pol, overlap_um=overlap_um)
        j = extract_junction_cv(pol)
        spec = ResistanceSpec(rho_c_ohm_cm2=rho_c)
        res = contact_resistance_tlm(pol, spec)
        base = BSIM4ModelCard.from_json(models_dir / f"{pol}_bsim4.json")
        vg = o["overlap"]["vg"]
        c0 = _bsim_cgs(base, vg)
        k = int(np.argmin(np.abs(np.abs(np.array(vg)) - extract_vg_abs)))
        tcad = np.asarray(o["overlap"]["cgs_F_per_cm"])
        noov = np.asarray(o["no_overlap"]["cgs_F_per_cm"])
        cgso = float((tcad[k] - c0[k]) * 100.0)
        plate = o["analytic"]["c_plate_overlap_F_per_cm"]
        o["analytic"]["extraction_vg"] = vg[k]
        o["analytic"]["increment_at_extraction_F_per_cm"] = float(tcad[k] - noov[k])
        o["analytic"]["increment_at_extraction_vs_plate_pct"] = (
            100.0 * ((tcad[k] - noov[k]) / plate - 1.0) if plate > 0 else None)
        o["analytic"]["cgso_vs_plate_pct"] = 100.0 * (cgso / (plate * 100.0) - 1.0) if plate > 0 else None
        fit = refit_rdsw(pol, models_dir, res["r_side_ohm_um"])
        fit["rdsw_analytic_ohm_um"] = res["rdsw_ohm_um"]
        res["refit"] = fit
        card = apply_parasitics(base, cgso_F_per_m=cgso, rdsw_ohm_um=res["rdsw_ohm_um"], junction=j)
        card.name = base.name
        card.save(models_dir / f"{pol}_bsim4_parasitics.json")
        card.save(models_dir / f"{pol}_bsim4_parasitics.lib")
        out[pol] = {"overlap": o, "junction": j, "resistance": res,
                    "bsim_cgs_cgso0_F_per_cm": c0.tolist(),
                    "cgso_extract_vg": vg[k], "cgso_F_per_m": cgso}
    (models_dir / "parasitics_extract.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    summary = {}
    for pol, d in out.items():
        summary[pol] = {
            "cgso_F_per_m": d["cgso_F_per_m"],
            "cgso_vs_plate_pct": d["overlap"]["analytic"]["cgso_vs_plate_pct"],
            "cj_F_per_m2": d["junction"]["cj_F_per_m2"],
            "pb_V": d["junction"]["pb_V"],
            "mj": d["junction"]["mj"],
            "cjsw_F_per_m": d["junction"]["cjsw_F_per_m"],
            "pbsw_V": d["junction"]["pbsw_V"],
            "mjsw": d["junction"]["mjsw"],
            "junction_analytic": d["junction"]["analytic"],
            "rdsw_analytic_ohm_um": d["resistance"]["rdsw_ohm_um"],
            "rdsw_refit": d["resistance"]["refit"],
        }
    return summary
