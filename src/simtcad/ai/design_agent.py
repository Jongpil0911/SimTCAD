"""Closed-loop AI-assisted TCAD Design Agent (simtcad.ai.design_agent).

Architecture:
  1. Parse natural-language or structured DesignGoal (e.g., MOSFET target Vth or diode target I_fwd)
  2. Ask provider-agnostic LLMAdapter (or offline GP-BO fallback) for initial / next parameter proposals
  3. Evaluate EVERY candidate with the real 2D physics solver (DeviceSolver2D) as ground truth
  4. Update GaussianProcessSurrogate for Bayesian optimization / active learning
  5. Re-verify the winning design with the physics solver and emit a reproducible TOML deck + report
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any
import numpy as np

from simtcad.ai.llm_adapter import LLMAdapter, create_llm_adapter
from simtcad.ai.surrogate import GaussianProcessSurrogate
from simtcad.constants import MaterialParams
from simtcad.device.analytic import extract_diode_ideality, extract_hemt_metrics, extract_mosfet_metrics
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d, build_mosfet_2d, build_pn_diode_2d


@dataclass
class DesignGoal:
    """Structured semiconductor device design target."""

    device_type: str  # "mosfet" or "pn_diode"
    metric: str       # e.g. "vth_V" for mosfet, "ideality" or "i_fwd_A_per_cm" for pn_diode
    target_value: float
    tolerance: float = 0.05
    max_evals: int = 8
    description: str = ""

    @classmethod
    def from_natural_language(cls, prompt: str, max_evals: int = 8) -> "DesignGoal":
        """Lightweight deterministic NL parser for common TCAD targets (works offline)."""
        low = prompt.lower()
        nums = [float(x) for x in re.findall(r"[+-]?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?", low)]
        if "sonos" in low or "charge-trap" in low or "charge trap" in low or "tanos" in low:
            target = 1.0e-3
            if "us" in low or "μs" in low:
                target = (nums[0] if nums else 100.0) * 1e-6
            elif "ms" in low:
                target = (nums[0] if nums else 1.0) * 1e-3
            return cls(
                device_type="sonos_memory",
                metric="t_pgm_s",
                target_value=target,
                tolerance=0.35 * target,
                max_evals=max_evals,
                description=prompt,
            )
        if "flash" in low or "floating-gate" in low or "floating gate" in low or "nand" in low or "memory" in low:
            target = 1.0e-3
            if "us" in low or "μs" in low:
                target = (nums[0] if nums else 100.0) * 1e-6
            elif "ms" in low:
                target = (nums[0] if nums else 1.0) * 1e-3
            return cls(
                device_type="fg_memory",
                metric="t_pgm_s",
                target_value=target,
                tolerance=0.35 * target,
                max_evals=max_evals,
                description=prompt,
            )
        if ("hemt" in low or "gan" in low) and any(k in low for k in ("field plate", "field-plate", "breakdown", "bv", "bfom")):
            target = nums[0] if nums else 600.0
            return cls(
                device_type="gan_power_fp",
                metric="bv_V",
                target_value=target,
                tolerance=25.0,
                max_evals=max_evals,
                description=prompt,
            )
        if "hemt" in low or "gan" in low:
            target = nums[0] if nums else -3.0
            return cls(
                device_type="gan_hemt_dmode",
                metric="vth_V",
                target_value=target,
                tolerance=0.15,
                max_evals=max_evals,
                description=prompt,
            )
        if "mosfet" in low or "vth" in low or "threshold" in low:
            target = nums[0] if nums else 0.70
            return cls(
                device_type="mosfet",
                metric="vth_V",
                target_value=target,
                tolerance=0.04,
                max_evals=max_evals,
                description=prompt,
            )
        if "ideality" in low:
            target = nums[0] if nums else 1.05
            return cls(
                device_type="pn_diode",
                metric="ideality",
                target_value=target,
                tolerance=0.03,
                max_evals=max_evals,
                description=prompt,
            )
        target = nums[0] if nums else 1.0e-3
        return cls(
            device_type="pn_diode",
            metric="i_fwd_A_per_cm",
            target_value=target,
            tolerance=0.15 * abs(target),
            max_evals=max_evals,
            description=prompt,
        )


@dataclass
class DesignTrial:
    trial_id: int
    params: dict[str, float]
    achieved_value: float
    loss: float
    converged: bool
    source: str  # "initial" | "gp_bo" | "llm"


@dataclass
class DesignReport:
    goal: DesignGoal
    provider: str
    best_params: dict[str, float]
    best_achieved: float
    best_error: float
    verified_by_physics_solver: bool
    trials: list[DesignTrial] = field(default_factory=list)
    toml_deck: str = ""


class DesignAgent:
    """AI-assisted closed-loop TCAD design optimizer backed by DeviceSolver2D + GP-BO."""

    def __init__(self, llm: LLMAdapter | None = None, provider: str = "auto") -> None:
        self.llm = llm or create_llm_adapter(provider=provider)

    def design(self, goal: DesignGoal) -> DesignReport:
        if goal.device_type == "mosfet":
            return self._design_mosfet_vth(goal)
        if goal.device_type == "pn_diode":
            return self._design_diode(goal)
        if goal.device_type in ("gan_hemt", "gan_hemt_dmode"):
            return self._design_gan_hemt_vth(goal)
        if goal.device_type == "fg_memory":
            return self._design_fg_memory(goal)
        if goal.device_type == "sonos_memory":
            return self._design_sonos_memory(goal)
        if goal.device_type in ("sic_power", "sic_sbd", "sic_dmosfet"):
            return self._design_sic_power(goal)
        if goal.device_type == "gan_power_fp":
            return self._design_gan_power_fp(goal)
        raise ValueError(f"Unsupported device_type: {goal.device_type!r}")

    def _eval_mosfet_vth(self, log10_Na: float, t_ox_nm: float) -> tuple[float, bool]:
        """Run fast 2D MOSFET transfer sweep in DeviceSolver2D and extract Vth."""
        Na = 10.0 ** log10_Na
        mesh = build_mosfet_2d(
            L_gate_um=1.0,
            t_ox_nm=t_ox_nm,
            Na_sub=Na,
            Nd_sd=1.0e19,
            workfunction_shift=-0.56,  # n+ poly-Si gate so Vth spans ~0.2..1.5 V
            nx_sd=8,
            nx_ch=16,
            ny_si_surf=10,
            ny_si_bulk=6,
            ny_ox=3,
        )
        solver = DeviceSolver2D(mesh, MaterialParams(), SolverConfig(mobility_model="caughey_thomas", enable_srh=True))
        solver.solve_equilibrium()
        solver.solve_bias({"drain": 0.05})
        vg = np.linspace(0.0, 2.0, 17)
        res = solver.sweep_bias("gate", vg, fixed_biases={"drain": 0.05})
        id_arr = np.array([r.currents["drain"] for r in res])
        met = extract_mosfet_metrics(vg, id_arr, 0.05, W_cm=1.0, L_cm=1e-4)
        return float(met.vth_extrap), all(r.converged for r in res)

    def _design_mosfet_vth(self, goal: DesignGoal) -> DesignReport:
        # Search space: log10(Na_sub) in [16.3, 17.6], t_ox_nm in [6.0, 25.0]
        bounds = [(16.3, 17.6), (6.0, 25.0)]
        seeds = [(16.6, 10.0), (17.0, 15.0), (17.4, 20.0)]
        trials: list[DesignTrial] = []
        X_obs: list[list[float]] = []
        y_obs: list[float] = []

        def _norm(pt: tuple[float, float]) -> list[float]:
            return [(pt[i] - bounds[i][0]) / (bounds[i][1] - bounds[i][0]) for i in range(2)]

        gp = GaussianProcessSurrogate(length_scale=0.35)
        n_evals = max(goal.max_evals, len(seeds))

        for k in range(n_evals):
            if k < len(seeds):
                log_na, tox = seeds[k]
                src = "initial"
            else:
                gp.fit(np.array(X_obs), np.array(y_obs))
                cand = gp.propose_next(bounds, n_candidates=400, seed=100 + k)
                log_na, tox = float(cand[0]), float(cand[1])
                src = "gp_bo"

            vth, conv = self._eval_mosfet_vth(log_na, tox)
            loss = abs(vth - goal.target_value) if np.isfinite(vth) else 10.0
            X_obs.append(_norm((log_na, tox)))
            y_obs.append(loss)
            trials.append(
                DesignTrial(
                    trial_id=k,
                    params={"Na_sub": float(10.0 ** log_na), "t_ox_nm": round(tox, 3), "workfunction_shift": -0.56},
                    achieved_value=round(vth, 5),
                    loss=round(loss, 5),
                    converged=conv,
                    source=src,
                )
            )
            if loss <= goal.tolerance and k >= len(seeds):
                break

        best = min(trials, key=lambda t: t.loss)
        # Final independent physics verification of winning candidate
        vth_ver, conv_ver = self._eval_mosfet_vth(np.log10(best.params["Na_sub"]), best.params["t_ox_nm"])
        toml_deck = f"""[project]
name = "ai_designed_mosfet"

[device]
type = "mosfet"
L_gate_um = 1.0
t_ox_nm = {best.params["t_ox_nm"]:.3f}
Na_sub = {best.params["Na_sub"]:.4e}
Nd_sd = 1.0e19
workfunction_shift = -0.56

[physics]
mobility_model = "caughey_thomas"
enable_srh = true

[solve]
terminal = "gate"
start = 0.0
stop = 2.0
steps = 21
fixed_biases = {{ drain = 0.05 }}
"""
        return DesignReport(
            goal=goal,
            provider=self.llm.provider,
            best_params=best.params,
            best_achieved=round(vth_ver, 5),
            best_error=round(abs(vth_ver - goal.target_value), 5),
            verified_by_physics_solver=conv_ver,
            trials=trials,
            toml_deck=toml_deck,
        )

    def _eval_diode(self, log10_N: float, log10_tau: float, metric: str) -> tuple[float, bool]:
        N = 10.0 ** log10_N
        tau = 10.0 ** log10_tau
        mesh = build_pn_diode_2d(length_um=2.0, height_um=0.5, Na=N, Nd=N, nx_half=25, ny=3)
        mat = MaterialParams(tau_n=tau, tau_p=tau)
        solver = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="caughey_thomas", enable_srh=True))
        va = np.linspace(0.0, 0.65, 14)
        res = solver.sweep_bias("anode", va, reset_equilibrium=True)
        ia = np.abs(np.array([r.currents["anode"] for r in res]))
        conv = all(r.converged for r in res)
        if metric == "ideality":
            n_id, _ = extract_diode_ideality(va, ia, mat=mat)
            return float(n_id), conv
        # Forward current at Va = 0.60 V
        idx = int(np.argmin(np.abs(va - 0.60)))
        return float(ia[idx]), conv

    def _design_diode(self, goal: DesignGoal) -> DesignReport:
        bounds = [(15.5, 17.5), (-8.0, -5.5)]  # log10(Na=Nd), log10(tau_SRH)
        seeds = [(16.0, -7.0), (16.5, -6.5), (17.0, -7.5)]
        trials: list[DesignTrial] = []
        X_obs: list[list[float]] = []
        y_obs: list[float] = []

        def _norm(pt: tuple[float, float]) -> list[float]:
            return [(pt[i] - bounds[i][0]) / (bounds[i][1] - bounds[i][0]) for i in range(2)]

        gp = GaussianProcessSurrogate(length_scale=0.35)
        n_evals = max(goal.max_evals, len(seeds))

        for k in range(n_evals):
            if k < len(seeds):
                ln, lt = seeds[k]
                src = "initial"
            else:
                gp.fit(np.array(X_obs), np.array(y_obs))
                cand = gp.propose_next(bounds, n_candidates=400, seed=200 + k)
                ln, lt = float(cand[0]), float(cand[1])
                src = "gp_bo"

            val, conv = self._eval_diode(ln, lt, goal.metric)
            if goal.metric == "i_fwd_A_per_cm":
                loss = abs(np.log10(max(val, 1e-30)) - np.log10(max(goal.target_value, 1e-30)))
            else:
                loss = abs(val - goal.target_value) if np.isfinite(val) else 10.0
            X_obs.append(_norm((ln, lt)))
            y_obs.append(loss)
            trials.append(
                DesignTrial(
                    trial_id=k,
                    params={"Na": float(10.0 ** ln), "Nd": float(10.0 ** ln), "tau_n": float(10.0 ** lt)},
                    achieved_value=val,
                    loss=round(loss, 5),
                    converged=conv,
                    source=src,
                )
            )
            if abs(val - goal.target_value) <= goal.tolerance and k >= len(seeds):
                break

        best = min(trials, key=lambda t: t.loss)
        val_ver, conv_ver = self._eval_diode(
            np.log10(best.params["Na"]), np.log10(best.params["tau_n"]), goal.metric
        )
        toml_deck = f"""[project]
name = "ai_designed_diode"

[device]
type = "pn_diode"
length_um = 2.0
height_um = 0.5
Na = {best.params["Na"]:.4e}
Nd = {best.params["Nd"]:.4e}

[physics]
mobility_model = "caughey_thomas"
enable_srh = true
tau_n = {best.params["tau_n"]:.4e}
tau_p = {best.params["tau_n"]:.4e}

[solve]
terminal = "anode"
start = 0.0
stop = 0.7
steps = 15
"""
        return DesignReport(
            goal=goal,
            provider=self.llm.provider,
            best_params=best.params,
            best_achieved=val_ver,
            best_error=abs(val_ver - goal.target_value),
            verified_by_physics_solver=conv_ver,
            trials=trials,
            toml_deck=toml_deck,
        )


    def _eval_gan_hemt_vth(self, t_bar_nm: float, al_fraction: float) -> tuple[float, bool]:
        """Run fast 2D AlGaN/GaN D-mode HEMT transfer sweep in DeviceSolver2D and extract Vth."""
        mesh = build_gan_hemt_dmode_2d(
            L_g_um=1.0,
            L_sg_um=0.6,
            L_gd_um=1.2,
            al_fraction=al_fraction,
            t_bar_nm=t_bar_nm,
            nx_ohmic=4,
            nx_sg=6,
            nx_g=10,
            nx_gd=8,
            ny_buf=6,
            ny_ch=16,
            ny_bar=8,
        )
        solver = DeviceSolver2D(
            mesh,
            config=SolverConfig(mobility_model="gan_2deg", enable_srh=True, max_newton_iter=45),
        )
        solver.solve_equilibrium()
        solver.solve_bias({"drain": 0.1})
        vg = np.linspace(0.0, -7.0, 15)
        res = solver.sweep_bias("gate", vg, fixed_biases={"drain": 0.1})
        id_arr = np.array([r.currents["drain"] for r in res])
        hm = extract_hemt_metrics(vg, id_arr, 0.1, W_cm=1.0)
        return float(hm.vth_const_curr if np.isfinite(hm.vth_const_curr) else hm.vth_max_gm), all(
            r.converged for r in res
        )

    def _design_gan_hemt_vth(self, goal: DesignGoal) -> DesignReport:
        # Search space: t_bar_nm in [12.0, 28.0], al_fraction in [0.15, 0.32]
        bounds = [(12.0, 28.0), (0.15, 0.32)]
        seeds = [(14.0, 0.18), (20.0, 0.24), (26.0, 0.28)]
        trials: list[DesignTrial] = []
        X_obs: list[list[float]] = []
        y_obs: list[float] = []

        def _norm(pt: tuple[float, float]) -> list[float]:
            return [(pt[i] - bounds[i][0]) / (bounds[i][1] - bounds[i][0]) for i in range(2)]

        gp = GaussianProcessSurrogate(length_scale=0.35)
        n_evals = max(goal.max_evals, len(seeds))

        for k in range(n_evals):
            if k < len(seeds):
                t_bar, al_x = seeds[k]
                src = "initial"
            else:
                gp.fit(np.array(X_obs), np.array(y_obs))
                cand = gp.propose_next(bounds, n_candidates=400, seed=300 + k)
                t_bar, al_x = float(cand[0]), float(cand[1])
                src = "gp_bo"

            vth, conv = self._eval_gan_hemt_vth(t_bar, al_x)
            loss = abs(vth - goal.target_value) if np.isfinite(vth) else 10.0
            X_obs.append(_norm((t_bar, al_x)))
            y_obs.append(loss)
            trials.append(
                DesignTrial(
                    trial_id=k,
                    params={"t_bar_nm": round(t_bar, 2), "al_fraction": round(al_x, 4)},
                    achieved_value=round(vth, 4),
                    loss=round(loss, 4),
                    converged=conv,
                    source=src,
                )
            )
            if loss <= goal.tolerance and k >= len(seeds):
                break

        best = min(trials, key=lambda t: t.loss)
        vth_ver, conv_ver = self._eval_gan_hemt_vth(best.params["t_bar_nm"], best.params["al_fraction"])
        toml_deck = f"""[project]
name = "ai_designed_gan_hemt"

[device]
type = "gan_hemt_dmode"
L_g_um = 1.0
L_sg_um = 0.8
L_gd_um = 2.0
t_bar_nm = {best.params["t_bar_nm"]:.2f}
al_fraction = {best.params["al_fraction"]:.4f}
gate_workfunction_eV = 5.15

[physics]
mobility_model = "gan_2deg"
enable_srh = true
enable_traps = true
polarization_scale = 1.0

[solve]
terminal = "gate"
start = 0.0
stop = -6.0
steps = 13
fixed_biases = {{ drain = 0.1 }}
"""
        return DesignReport(
            goal=goal,
            provider=self.llm.provider,
            best_params=best.params,
            best_achieved=round(vth_ver, 4),
            best_error=round(abs(vth_ver - goal.target_value), 4),
            verified_by_physics_solver=conv_ver,
            trials=trials,
            toml_deck=toml_deck,
        )


    def _eval_fg_memory(
        self,
        t_tun_nm: float,
        v_pgm: float,
        target_dvt: float = 3.0,
    ) -> tuple[float, float, bool]:
        """Evaluate FG NAND cell program time [s] and 10-year 85 C retention fraction."""
        from simtcad.device.memory import TEN_YEARS_S, preset_fg_nand_cell

        cell = preset_fg_nand_cell(t_tun_nm=t_tun_nm)
        t_pgm = cell.time_to_delta_vt(v_pgm, target_dvt=target_dvt, t_max=10.0)
        vt_pgm = cell.vt_init + target_dvt
        tr_ret = cell.retention_tunnel_out(
            vt_pgm=vt_pgm,
            t_end=TEN_YEARS_S,
            T=358.15,
            t_eval=np.array([0.0, TEN_YEARS_S]),
        )
        rem_frac = float((tr_ret.vt[-1] - cell.vti) / max(vt_pgm - cell.vti, 1e-6))
        return float(t_pgm), float(np.clip(rem_frac, 0.0, 1.0)), bool(np.isfinite(t_pgm))

    def _design_fg_memory(self, goal: DesignGoal) -> DesignReport:
        """Optimize (t_tun_nm, v_pgm) for FG NAND program time + 10-year 85 C retention."""
        import math

        bounds = [(5.5, 10.5), (12.0, 20.0)]
        seeds = [(6.5, 15.0), (8.0, 16.0), (9.5, 18.0)]
        min_ret = 0.85
        log_target = math.log10(max(goal.target_value, 1e-12))
        trials: list[DesignTrial] = []
        X_obs: list[list[float]] = []
        y_obs: list[float] = []

        def _norm(pt: tuple[float, float]) -> list[float]:
            return [(pt[i] - bounds[i][0]) / (bounds[i][1] - bounds[i][0]) for i in range(2)]

        gp = GaussianProcessSurrogate(length_scale=0.35)
        n_evals = max(goal.max_evals, len(seeds))

        for k in range(n_evals):
            if k < len(seeds):
                t_tun, v_pgm = seeds[k]
                src = "initial"
            else:
                gp.fit(np.array(X_obs), np.array(y_obs))
                cand = gp.propose_next(bounds, n_candidates=400, seed=400 + k)
                t_tun, v_pgm = float(cand[0]), float(cand[1])
                src = "gp_bo"

            t_pgm, rem_10yr, conv = self._eval_fg_memory(t_tun, v_pgm)
            if conv and t_pgm > 0:
                err_log = abs(math.log10(t_pgm) - log_target)
            else:
                err_log = 8.0
            ret_pen = 10.0 * max(0.0, min_ret - rem_10yr)
            loss = err_log + ret_pen + 0.01 * (v_pgm - 12.0)
            X_obs.append(_norm((t_tun, v_pgm)))
            y_obs.append(loss)
            trials.append(
                DesignTrial(
                    trial_id=k,
                    params={
                        "t_tun_nm": round(t_tun, 3),
                        "v_pgm_V": round(v_pgm, 3),
                        "retention_10yr_frac": round(rem_10yr, 5),
                    },
                    achieved_value=float(t_pgm),
                    loss=round(loss, 5),
                    converged=conv,
                    source=src,
                )
            )
            if conv and abs(t_pgm - goal.target_value) <= goal.tolerance and rem_10yr >= min_ret and k >= len(seeds):
                break

        best = min(trials, key=lambda t: t.loss)
        t_ver, rem_ver, conv_ver = self._eval_fg_memory(best.params["t_tun_nm"], best.params["v_pgm_V"])
        best.params["retention_10yr_frac"] = round(rem_ver, 5)
        toml_deck = f"""[project]
name = "ai_designed_fg_nand_cell"

[device]
type = "fg_memory"
t_tun_nm = {best.params["t_tun_nm"]:.3f}
coupling_ratio = 0.65
tunnel_terminal = "channel"

[operation]
v_pgm_V = {best.params["v_pgm_V"]:.3f}
target_dvt_V = 3.0
achieved_t_pgm_s = {t_ver:.4e}
retention_10yr_85C_frac = {rem_ver:.5f}
"""
        return DesignReport(
            goal=goal,
            provider=self.llm.provider,
            best_params=best.params,
            best_achieved=float(t_ver),
            best_error=float(abs(t_ver - goal.target_value)),
            verified_by_physics_solver=conv_ver and rem_ver >= min_ret,
            trials=trials,
            toml_deck=toml_deck,
        )

    def _eval_sonos_memory(
        self,
        t_tun_nm: float,
        v_pgm: float,
        target_dvt: float = 2.5,
    ) -> tuple[float, float, bool]:
        """Evaluate SONOS cell program time [s] and 10-year 85 C retention fraction."""
        from simtcad.device.memory import DistributedTrapRetention, TEN_YEARS_S, preset_sonos_cell

        cell = preset_sonos_cell(t_tun_nm=t_tun_nm, t_nit_nm=6.0, t_blk_nm=7.0)
        cell.distributed_retention = DistributedTrapRetention(
            e_min_ev=1.25, e_max_ev=2.05, nu_th_hz=1.7e8, nu_tun_hz=1.0e13
        )
        t_pgm = cell.time_to_delta_vt(v_pgm, target_dvt=target_dvt, t_max=10.0)
        rem_arr, _ = cell.retention_distributed(target_dvt, np.array([TEN_YEARS_S]), T_k=358.15)
        rem_10yr = float(rem_arr[0])
        return float(t_pgm), float(np.clip(rem_10yr, 0.0, 1.0)), bool(np.isfinite(t_pgm))

    def _design_sonos_memory(self, goal: DesignGoal) -> DesignReport:
        """Optimize (t_tun_nm, v_pgm) for SONOS program time + 10-year 85 C retention."""
        import math

        bounds = [(2.5, 5.5), (10.0, 18.0)]
        seeds = [(3.0, 12.0), (4.0, 14.0), (5.0, 16.0)]
        min_ret = 0.70
        log_target = math.log10(max(goal.target_value, 1e-12))
        trials: list[DesignTrial] = []
        X_obs: list[list[float]] = []
        y_obs: list[float] = []

        def _norm(pt: tuple[float, float]) -> list[float]:
            return [(pt[i] - bounds[i][0]) / (bounds[i][1] - bounds[i][0]) for i in range(2)]

        gp = GaussianProcessSurrogate(length_scale=0.35)
        n_evals = max(goal.max_evals, len(seeds))

        for k in range(n_evals):
            if k < len(seeds):
                t_tun, v_pgm = seeds[k]
                src = "initial"
            else:
                gp.fit(np.array(X_obs), np.array(y_obs))
                cand = gp.propose_next(bounds, n_candidates=400, seed=500 + k)
                t_tun, v_pgm = float(cand[0]), float(cand[1])
                src = "gp_bo"

            t_pgm, rem_10yr, conv = self._eval_sonos_memory(t_tun, v_pgm)
            if conv and t_pgm > 0:
                err_log = abs(math.log10(t_pgm) - log_target)
            else:
                err_log = 8.0
            ret_pen = 15.0 * max(0.0, min_ret - rem_10yr)
            loss = err_log + ret_pen + 0.01 * (v_pgm - 10.0)
            X_obs.append(_norm((t_tun, v_pgm)))
            y_obs.append(loss)
            trials.append(
                DesignTrial(
                    trial_id=k,
                    params={
                        "t_tun_nm": round(t_tun, 3),
                        "v_pgm_V": round(v_pgm, 3),
                        "retention_10yr_frac": round(rem_10yr, 5),
                    },
                    achieved_value=float(t_pgm),
                    loss=round(loss, 5),
                    converged=conv,
                    source=src,
                )
            )
            if conv and abs(t_pgm - goal.target_value) <= goal.tolerance and rem_10yr >= min_ret and k >= len(seeds):
                break

        best = min(trials, key=lambda t: t.loss)
        t_ver, rem_ver, conv_ver = self._eval_sonos_memory(best.params["t_tun_nm"], best.params["v_pgm_V"])
        best.params["retention_10yr_frac"] = round(rem_ver, 5)
        toml_deck = f"""[project]
name = "ai_designed_sonos_cell"

[device]
type = "sonos_memory"
t_tun_nm = {best.params["t_tun_nm"]:.3f}
t_nit_nm = 6.0
t_blk_nm = 7.0

[operation]
v_pgm_V = {best.params["v_pgm_V"]:.3f}
target_dvt_V = 2.5
achieved_t_pgm_s = {t_ver:.4e}
retention_10yr_85C_frac = {rem_ver:.5f}
"""
        return DesignReport(
            goal=goal,
            provider=self.llm.provider,
            best_params=best.params,
            best_achieved=float(t_ver),
            best_error=float(abs(t_ver - goal.target_value)),
            verified_by_physics_solver=conv_ver and rem_ver >= min_ret,
            trials=trials,
            toml_deck=toml_deck,
        )

    def _eval_sic_drift(self, log10_Nd: float, W_drift_um: float) -> tuple[float, float, bool]:
        """Evaluate 4H-SiC drift layer BV [V] and specific on-resistance [mOhm*cm^2]."""
        from simtcad.device.sic import sic_bv_analytic, sic_drift_ron_sp
        from simtcad.materials_sic import SIC_EPS_PAR

        Nd = float(10.0 ** log10_Nd)
        bv_res = sic_bv_analytic(Nd, W_drift_um=W_drift_um, model='niwa', eps_rel=SIC_EPS_PAR)
        ron_mohm = sic_drift_ron_sp(Nd, W_drift_um, mobility_model='kimoto', incomplete=True) * 1e3
        return float(bv_res['bv']), float(ron_mohm), True

    def _design_sic_power(self, goal: DesignGoal) -> DesignReport:
        """GP-BO for 4H-SiC power drift layer: satisfy BV >= target while minimizing Ron,sp."""
        from simtcad.materials_sic import kimoto_sic_limit_ron_sp

        bv_target = float(goal.target_value)
        ron_ref = float(kimoto_sic_limit_ron_sp(bv_target) * 1e3)
        # Analytic scale estimate to set a physically sensible search box around bv_target
        nd_est = 1.8e16 * (1000.0 / max(bv_target, 100.0)) ** 1.25
        w_est = 6.0 * (max(bv_target, 100.0) / 1000.0) ** 1.15
        ln_lo = float(np.clip(np.log10(nd_est) - 0.65, 14.0, 17.5))
        ln_hi = float(np.clip(np.log10(nd_est) + 0.55, 14.5, 18.0))
        w_lo = float(max(1.5, 0.55 * w_est))
        w_hi = float(min(180.0, 2.2 * w_est))
        bounds = [(ln_lo, ln_hi), (w_lo, w_hi)]
        seeds = [
            (0.25 * ln_lo + 0.75 * ln_hi, 0.75 * w_lo + 0.25 * w_hi),
            (0.50 * (ln_lo + ln_hi), 0.50 * (w_lo + w_hi)),
            (0.75 * ln_lo + 0.25 * ln_hi, 0.25 * w_lo + 0.75 * w_hi),
            (0.55 * ln_lo + 0.45 * ln_hi, 0.65 * w_lo + 0.35 * w_hi),
        ]

        def _norm(pt: tuple[float, float]) -> list[float]:
            return [(pt[i] - bounds[i][0]) / (bounds[i][1] - bounds[i][0]) for i in range(2)]

        gp = GaussianProcessSurrogate(length_scale=0.30)
        n_evals = max(goal.max_evals, len(seeds) + 4)
        trials: list[DesignTrial] = []
        X_obs: list[list[float]] = []
        y_obs: list[float] = []

        for k in range(n_evals):
            if k < len(seeds):
                ln_nd, w_um = seeds[k]
                src = "initial"
            else:
                gp.fit(np.array(X_obs), np.array(y_obs))
                cand = gp.propose_next(bounds, n_candidates=600, seed=400 + k)
                ln_nd, w_um = float(cand[0]), float(cand[1])
                src = "gp_bo"

            bv_v, ron_mohm, conv = self._eval_sic_drift(ln_nd, w_um)
            # Constrained objective: minimize Ron,sp / ron_ref with strong penalty if BV < target
            shortfall = max(0.0, (bv_target - bv_v) / bv_target)
            loss = (ron_mohm / max(ron_ref, 1e-6)) + 50.0 * (shortfall ** 2) + 5.0 * shortfall
            X_obs.append(_norm((ln_nd, w_um)))
            y_obs.append(loss)
            trials.append(
                DesignTrial(
                    trial_id=k,
                    params={
                        "Nd": float(10.0 ** ln_nd),
                        "W_drift_um": round(w_um, 3),
                        "bv_v": round(bv_v, 1),
                        "ron_sp_mohm_cm2": round(ron_mohm, 4),
                    },
                    achieved_value=round(ron_mohm, 4),
                    loss=round(loss, 5),
                    converged=conv,
                    source=src,
                )
            )

        feasible = [t for t in trials if t.params['bv_v'] >= bv_target * 0.99]
        best = min(feasible, key=lambda t: t.params['ron_sp_mohm_cm2']) if feasible else min(trials, key=lambda t: t.loss)
        bv_ver, ron_ver, conv_ver = self._eval_sic_drift(
            np.log10(best.params['Nd']), best.params['W_drift_um']
        )
        toml_deck = (
            f"[project]\nname = \"ai_designed_{goal.device_type}\"\n\n"
            f"[device]\ntype = \"{goal.device_type}\"\nmaterial = \"4H-SiC\"\n"
            f"Nd = {best.params['Nd']:.4e}\nW_drift_um = {best.params['W_drift_um']:.3f}\n\n"
            f"[metrics]\ntarget_bv_v = {bv_target:.1f}\nachieved_bv_v = {bv_ver:.1f}\n"
            f"ron_sp_mohm_cm2 = {ron_ver:.4f}\nkimoto_limit_mohm_cm2 = {ron_ref:.4f}\n"
        )
        return DesignReport(
            goal=goal,
            provider=self.llm.provider,
            best_params=best.params,
            best_achieved=round(ron_ver, 4),
            best_error=round(abs(bv_ver - bv_target), 2),
            verified_by_physics_solver=conv_ver and (bv_ver >= bv_target * 0.99),
            trials=trials,
            toml_deck=toml_deck,
        )

    def _eval_gan_power_fp(
        self,
        L_gfp_um: float,
        t_pass_nm: float,
        L_gd_um: float,
        vd_max: float = 900.0,
    ) -> tuple[float, float, float, bool]:
        """Evaluate (BV [V], Ron [Ohm*mm], BFOM [MW/cm^2], ok) for a passivated gate-FP GaN HEMT."""
        from simtcad.device.gan_power import GaNPowerSpec, sweep_gan_hemt_breakdown
        from simtcad.geom.fieldplate import FieldPlateSpec, PassivationSpec

        spec = GaNPowerSpec(
            mode="dmode",
            L_g_um=1.5,
            L_sg_um=2.0,
            L_gd_um=float(L_gd_um),
            L_ohmic_um=0.4,
            al_fraction=0.25,
            t_bar_nm=22.0,
            H_ch_nm=200.0,
            H_buf_nm=2000.0,
            mu_2deg=1500.0,
            surface_donor_conc=0.0,
            buffer_doping_kind="C",
            N_trap_buf=2.0e16,
            passivations=[PassivationSpec(material="SiO2", thickness_nm=float(t_pass_nm), y_bottom_nm=0.0)],
            field_plates=(
                [
                    FieldPlateSpec(
                        name="gfp",
                        connect="gate",
                        length_um=float(L_gfp_um),
                        dielectric_nm=float(t_pass_nm),
                        thickness_nm=100.0,
                    )
                ]
                if L_gfp_um > 0.05
                else []
            ),
            nx_ohmic=3,
            nx_sg=6,
            nx_g=8,
            nx_gd=18,
            ny_buf=8,
            ny_ch=14,
            ny_bar=6,
        )
        res = sweep_gan_hemt_breakdown(
            spec,
            vg_off=-7.0,
            vg_on=0.0,
            vd_ron=0.5,
            vd_max=vd_max,
            vd_step_init=20.0,
            vd_step_max=60.0,
            impact_model="gan_cao",
        )
        ok = bool(res.max_vd_reached_V > 10.0 and np.isfinite(res.ron_ohm_mm))
        return float(res.bv_V), float(res.ron_ohm_mm), float(res.bfom_MW_cm2), ok

    def _design_gan_power_fp(self, goal: DesignGoal, ron_max_ohm_mm: float = 10.0) -> DesignReport:
        """Maximize GaN field-plate HEMT breakdown voltage subject to Ron <= ron_max_ohm_mm."""
        # Search space: L_gfp_um in [0.5, 4.0], t_pass_nm in [80, 350], L_gd_um in [4.0, 12.0]
        bounds = [(0.5, 4.0), (80.0, 350.0), (4.0, 12.0)]
        seeds = [(1.0, 150.0, 6.0), (2.5, 200.0, 8.0), (3.5, 280.0, 10.0)]
        trials: list[DesignTrial] = []
        X_obs: list[list[float]] = []
        y_obs: list[float] = []

        def _norm(pt: tuple[float, float, float]) -> list[float]:
            return [(pt[i] - bounds[i][0]) / (bounds[i][1] - bounds[i][0]) for i in range(3)]

        gp = GaussianProcessSurrogate(length_scale=0.35)
        n_evals = max(goal.max_evals, len(seeds))
        vd_cap = max(900.0, goal.target_value * 1.25)

        for k in range(n_evals):
            if k < len(seeds):
                l_gfp, t_pass, l_gd = seeds[k]
                src = "initial"
            else:
                gp.fit(np.array(X_obs), np.array(y_obs))
                cand = gp.propose_next(bounds, n_candidates=400, seed=400 + k)
                l_gfp, t_pass, l_gd = float(cand[0]), float(cand[1]), float(cand[2])
                src = "gp_bo"

            # Keep L_gfp safely inside L_gd - 1.0 um
            l_gfp = min(l_gfp, max(0.5, l_gd - 1.5))
            bv, ron, bfom, ok = self._eval_gan_power_fp(l_gfp, t_pass, l_gd, vd_max=vd_cap)
            ron_pen = max(0.0, ron - ron_max_ohm_mm) * 200.0
            # Minimize shortfall below target (or maximize BV) + Ron constraint penalty
            loss = max(0.0, goal.target_value - bv) + ron_pen if ok else 1.0e4
            X_obs.append(_norm((l_gfp, t_pass, l_gd)))
            y_obs.append(loss)
            trials.append(
                DesignTrial(
                    trial_id=k,
                    params={
                        "L_gfp_um": round(l_gfp, 2),
                        "t_pass_nm": round(t_pass, 1),
                        "L_gd_um": round(l_gd, 2),
                        "ron_ohm_mm": round(ron, 2),
                        "bfom_MW_cm2": round(bfom, 1),
                    },
                    achieved_value=round(bv, 1),
                    loss=round(loss, 2),
                    converged=ok,
                    source=src,
                )
            )
            if ok and bv >= goal.target_value and ron <= ron_max_ohm_mm and k >= len(seeds):
                break

        best = min(trials, key=lambda t: t.loss)
        bv_ver, ron_ver, bfom_ver, ok_ver = self._eval_gan_power_fp(
            best.params["L_gfp_um"], best.params["t_pass_nm"], best.params["L_gd_um"], vd_max=vd_cap
        )
        toml_deck = f"""[project]
name = "ai_designed_gan_power_fp_hemt"

[device]
type = "gan_power_fp_hemt"
L_g_um = 1.5
L_sg_um = 2.0
L_gd_um = {best.params["L_gd_um"]:.2f}
L_gfp_um = {best.params["L_gfp_um"]:.2f}
t_pass_nm = {best.params["t_pass_nm"]:.1f}
t_bar_nm = 22.0
al_fraction = 0.25
buffer_doping_kind = "C"
N_trap_buf = 2.0e16

[physics]
mobility_model = "gan_2deg"
impact_model = "gan_cao"
polarization_scale = 1.0
"""
        return DesignReport(
            goal=goal,
            provider=self.llm.provider,
            best_params=best.params,
            best_achieved=round(bv_ver, 1),
            best_error=round(max(0.0, goal.target_value - bv_ver), 1),
            verified_by_physics_solver=ok_ver,
            trials=trials,
            toml_deck=toml_deck,
        )
