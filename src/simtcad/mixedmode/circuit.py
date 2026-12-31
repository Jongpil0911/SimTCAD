"""Modified Nodal Analysis (MNA) mixed-mode circuit-device solver.

Implements DC operating point, DC sweep, and transient (BDF1 / BDF2 /
Trapezoidal) analyses coupling linear/compact circuit elements with 2D
finite-volume drift-diffusion TCAD devices via Two-Level Newton with exact
Schur-complement device Jacobians.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.transient import TransientConfig, TrapSpec
from simtcad.geom.mesh2d import Mesh2D
from simtcad.mixedmode.elements import (
    BSIM4Element,
    Capacitor,
    CurrentSource,
    Inductor,
    Resistor,
    ShockleyDiode,
    TCADDeviceElement,
    VoltageSource,
    normalize_node,
)
from simtcad.mixedmode.waveforms import CircuitWaveform, DCWaveform, coerce_waveform


@dataclass
class MixedModeConfig:
    """Numerical settings for the outer MNA Newton and transient loops."""

    max_newton_iter: int = 40
    v_tol: float = 1.0e-7          # Node voltage update tolerance [V]
    i_tol: float = 1.0e-11         # KCL / branch current residual tolerance [A]
    rel_tol: float = 1.0e-5        # Relative KCL tolerance
    max_dv_step: float = 0.35      # Max outer node-voltage Newton step [V]
    gmin: float = 1.0e-12          # Node-to-ground Gmin shunt [S]
    source_step_n: int = 8         # Fallback source-stepping stages for DC OP
    verbose: bool = False


@dataclass
class DCResult:
    """Result of a mixed-mode DC operating point analysis."""

    node_voltages: dict[str, float]
    branch_currents: dict[str, float]
    device_currents: dict[str, dict[str, float]]
    converged: bool
    outer_iters: int
    residual_norm: float
    wall_time_s: float

    def v(self, node: str) -> float:
        n = normalize_node(node)
        return 0.0 if n == "0" else float(self.node_voltages[n])


@dataclass
class DCSweepResult:
    """Result of a mixed-mode DC sweep analysis."""

    source_name: str
    sweep_values: np.ndarray
    node_voltages: dict[str, np.ndarray]
    branch_currents: dict[str, np.ndarray]
    device_currents: dict[str, dict[str, np.ndarray]]
    converged: bool
    point_converged: list[bool]
    wall_time_s: float

    def v(self, node: str) -> np.ndarray:
        n = normalize_node(node)
        if n == "0":
            return np.zeros_like(self.sweep_values)
        return self.node_voltages[n]


@dataclass
class MixedTransientResult:
    """Result of a mixed-mode transient circuit-device simulation."""

    time: np.ndarray
    node_voltages: dict[str, np.ndarray]
    branch_currents: dict[str, np.ndarray]
    device_currents: dict[str, dict[str, np.ndarray]]
    device_currents_cond: dict[str, dict[str, np.ndarray]]
    device_currents_disp: dict[str, dict[str, np.ndarray]]
    method: str
    converged: bool
    n_steps: int
    n_rejected: int
    total_outer_iters: int
    wall_time_s: float

    def v(self, node: str) -> np.ndarray:
        n = normalize_node(node)
        if n == "0":
            return np.zeros_like(self.time)
        return self.node_voltages[n]


class Circuit:
    """Mixed-mode circuit builder and MNA solver.

    Supports fluent Python scripting:

        import simtcad as ot
        ckt = (
            ot.circuit("diode_load")
            .add_vsource("V1", "in", "0", 1.0)
            .add_resistor("R1", "in", "n1", 100.0)
            .add_device("D1", ot.pn_diode(), {"anode": "n1", "cathode": "0"})
        )
        dc = ckt.solve_dc()
    """

    def __init__(self, name: str = "circuit", config: MixedModeConfig | None = None) -> None:
        self.name = name
        self.config = config or MixedModeConfig()

        self.resistors: list[Resistor] = []
        self.capacitors: list[Capacitor] = []
        self.inductors: list[Inductor] = []
        self.vsources: list[VoltageSource] = []
        self.isources: list[CurrentSource] = []
        self.diodes: list[ShockleyDiode] = []
        self.bsim4_elements: list[BSIM4Element] = []
        self.tcad_devices: list[TCADDeviceElement] = []
        self._node_ic: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Fluent element builders
    # ------------------------------------------------------------------
    def add_resistor(self, name: str, n_pos: str, n_neg: str, resistance: float) -> "Circuit":
        self.resistors.append(Resistor(name, n_pos, n_neg, float(resistance)))
        return self

    def add_capacitor(
        self, name: str, n_pos: str, n_neg: str, capacitance: float, *, ic: float | None = None
    ) -> "Circuit":
        self.capacitors.append(Capacitor(name, n_pos, n_neg, float(capacitance), ic=ic))
        return self

    def add_inductor(
        self,
        name: str,
        n_pos: str,
        n_neg: str,
        inductance: float,
        *,
        r_series: float = 0.0,
        ic: float | None = None,
    ) -> "Circuit":
        self.inductors.append(
            Inductor(name, n_pos, n_neg, float(inductance), r_series=float(r_series), ic=ic)
        )
        return self

    def add_vsource(
        self, name: str, n_pos: str, n_neg: str, value: float | int | CircuitWaveform
    ) -> "Circuit":
        self.vsources.append(VoltageSource(name, n_pos, n_neg, value))
        return self

    def add_isource(
        self, name: str, n_pos: str, n_neg: str, value: float | int | CircuitWaveform
    ) -> "Circuit":
        self.isources.append(CurrentSource(name, n_pos, n_neg, value))
        return self

    def add_diode(
        self,
        name: str,
        n_anode: str,
        n_cathode: str,
        *,
        i_s: float = 1e-14,
        n_ideal: float = 1.0,
        v_t: float = 0.02585199,
        c_j: float = 0.0,
    ) -> "Circuit":
        self.diodes.append(
            ShockleyDiode(
                name, n_anode, n_cathode, i_s=i_s, n_ideal=n_ideal, v_t=v_t, c_j=c_j
            )
        )
        return self

    def add_bsim4(
        self,
        name: str,
        n_drain: str,
        n_gate: str,
        n_source: str,
        n_bulk: str,
        model: Any,
        *,
        w_m: float = 2.0e-6,
        l_m: float = 1.0e-6,
    ) -> "Circuit":
        self.bsim4_elements.append(
            BSIM4Element(name, n_drain, n_gate, n_source, n_bulk, model=model, w_m=w_m, l_m=l_m)
        )
        return self

    def add_device(
        self,
        name: str,
        device: Any,
        nodes: Mapping[str, str],
        *,
        width_cm: float | None = None,
        width_um: float | None = None,
        area_scale: float | None = None,
        solver_config: SolverConfig | None = None,
        transient_config: TransientConfig | None = None,
        traps: Sequence[TrapSpec] | None = None,
    ) -> "Circuit":
        """Attach a 2D (or thin-2D 1D) TCAD device to the circuit.

        device may be a DeviceSolver2D, an simtcad.api.Device, or a Mesh2D.
        Width scaling can be specified via width_um, width_cm, or area_scale.
        """
        if isinstance(device, DeviceSolver2D):
            solver = device
        elif isinstance(device, Mesh2D):
            solver = DeviceSolver2D(device, config=solver_config or SolverConfig())
        elif hasattr(device, "_build_solver") and callable(device._build_solver):
            solver = device._build_solver()
        elif hasattr(device, "solver") and isinstance(device.solver, DeviceSolver2D):
            solver = device.solver
        elif hasattr(device, "mesh") and isinstance(device.mesh, Mesh2D):
            cfg = getattr(device, "config", None) or solver_config or SolverConfig()
            solver = DeviceSolver2D(device.mesh, config=cfg)
        else:
            raise TypeError(
                f"add_device expects DeviceSolver2D, simtcad.Device, or Mesh2D; got {type(device)!r}"
            )

        scale = 1.0
        if area_scale is not None:
            scale = float(area_scale)
        elif width_cm is not None:
            scale = float(width_cm) / float(solver.mesh.width)
        elif width_um is not None:
            scale = (float(width_um) * 1.0e-4) / float(solver.mesh.width)

        elem = TCADDeviceElement(
            name=name,
            solver=solver,
            nodes=nodes,
            area_scale=scale,
            traps=traps,
            transient_config=transient_config,
        )
        self.tcad_devices.append(elem)
        return self

    def set_ic(self, node: str, voltage: float) -> "Circuit":
        """Set an initial voltage hint for a circuit node."""
        n = normalize_node(node)
        if n != "0":
            self._node_ic[n] = float(voltage)
        return self

    # ------------------------------------------------------------------
    # Indexing and MNA topology
    # ------------------------------------------------------------------
    def _build_index(self) -> tuple[list[str], dict[str, int], list[str], dict[str, int]]:
        node_set: set[str] = set()
        for r in self.resistors:
            node_set.update((r.n_pos, r.n_neg))
        for c in self.capacitors:
            node_set.update((c.n_pos, c.n_neg))
        for l in self.inductors:
            node_set.update((l.n_pos, l.n_neg))
        for v in self.vsources:
            node_set.update((v.n_pos, v.n_neg))
        for i in self.isources:
            node_set.update((i.n_pos, i.n_neg))
        for d in self.diodes:
            node_set.update((d.n_anode, d.n_cathode))
        for m in self.bsim4_elements:
            node_set.update((m.n_drain, m.n_gate, m.n_source, m.n_bulk))
        for td in self.tcad_devices:
            node_set.update(td.nodes.values())

        node_set.discard("0")
        node_names = sorted(node_set)
        node_idx = {n: k for k, n in enumerate(node_names)}

        branch_names: list[str] = []
        branch_idx: dict[str, int] = {}
        offset = len(node_names)
        for v in self.vsources:
            branch_idx[v.name] = offset + len(branch_names)
            branch_names.append(v.name)
        for l in self.inductors:
            branch_idx[l.name] = offset + len(branch_names)
            branch_names.append(l.name)

        return node_names, node_idx, branch_names, branch_idx

    @staticmethod
    def _v_of(x: np.ndarray, node_idx: dict[str, int], node: str) -> float:
        if node == "0":
            return 0.0
        return float(x[node_idx[node]])

    # ------------------------------------------------------------------
    # MNA residual and Jacobian assembly
    # ------------------------------------------------------------------
    def _assemble_mna(
        self,
        x: np.ndarray,
        node_names: list[str],
        node_idx: dict[str, int],
        branch_idx: dict[str, int],
        *,
        t: float,
        mode: str,
        dt: float = 0.0,
        method: str = "bdf1",
        dt_prev: float | None = None,
        source_scale: float = 1.0,
        source_overrides: Mapping[str, float] | None = None,
        cap_hist: Mapping[str, float] | None = None,
        ind_hist: Mapping[str, float] | None = None,
        diode_hist: Mapping[str, float] | None = None,
        c0: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, dict[str, float]], bool]:
        n_v = len(node_names)
        n_tot = n_v + len(branch_idx)
        F = np.zeros(n_tot, dtype=np.float64)
        J = np.zeros((n_tot, n_tot), dtype=np.float64)

        gmin = self.config.gmin
        if gmin > 0.0:
            for k in range(n_v):
                F[k] += gmin * x[k]
                J[k, k] += gmin

        # 1. Resistors
        for r in self.resistors:
            g = 1.0 / r.resistance
            vp = self._v_of(x, node_idx, r.n_pos)
            vn = self._v_of(x, node_idx, r.n_neg)
            curr = g * (vp - vn)
            ip = node_idx.get(r.n_pos, -1)
            in_ = node_idx.get(r.n_neg, -1)
            if ip >= 0:
                F[ip] += curr
                J[ip, ip] += g
                if in_ >= 0:
                    J[ip, in_] -= g
            if in_ >= 0:
                F[in_] -= curr
                J[in_, in_] += g
                if ip >= 0:
                    J[in_, ip] -= g

        # 2. Capacitors
        if mode != "steady" and c0 > 0.0 and cap_hist is not None:
            for c in self.capacitors:
                if c.capacitance <= 0.0:
                    continue
                vp = self._v_of(x, node_idx, c.n_pos)
                vn = self._v_of(x, node_idx, c.n_neg)
                vc = vp - vn
                geq = c0 * c.capacitance
                curr = c.capacitance * (c0 * vc - cap_hist[c.name])
                ip = node_idx.get(c.n_pos, -1)
                in_ = node_idx.get(c.n_neg, -1)
                if ip >= 0:
                    F[ip] += curr
                    J[ip, ip] += geq
                    if in_ >= 0:
                        J[ip, in_] -= geq
                if in_ >= 0:
                    F[in_] -= curr
                    J[in_, in_] += geq
                    if ip >= 0:
                        J[in_, ip] -= geq

        # 3. Inductors
        for l in self.inductors:
            ib = branch_idx[l.name]
            il = float(x[ib])
            vp = self._v_of(x, node_idx, l.n_pos)
            vn = self._v_of(x, node_idx, l.n_neg)
            ip = node_idx.get(l.n_pos, -1)
            in_ = node_idx.get(l.n_neg, -1)
            if ip >= 0:
                F[ip] += il
                J[ip, ib] += 1.0
                J[ib, ip] += 1.0
            if in_ >= 0:
                F[in_] -= il
                J[in_, ib] -= 1.0
                J[ib, in_] -= 1.0
            if mode == "steady" or c0 <= 0.0 or ind_hist is None:
                F[ib] += (vp - vn) - l.r_series * il
                J[ib, ib] -= l.r_series
            else:
                F[ib] += (vp - vn) - l.r_series * il - l.inductance * (c0 * il - ind_hist[l.name])
                J[ib, ib] -= l.r_series + c0 * l.inductance

        # 4. Voltage sources
        for v in self.vsources:
            ib = branch_idx[v.name]
            iv = float(x[ib])
            vp = self._v_of(x, node_idx, v.n_pos)
            vn = self._v_of(x, node_idx, v.n_neg)
            if source_overrides and v.name in source_overrides:
                v_val = float(source_overrides[v.name])
            else:
                v_val = v.waveform.dc_value() if mode == "steady" else v.waveform(t)
            v_val *= source_scale

            ip = node_idx.get(v.n_pos, -1)
            in_ = node_idx.get(v.n_neg, -1)
            if ip >= 0:
                F[ip] += iv
                J[ip, ib] += 1.0
                J[ib, ip] += 1.0
            if in_ >= 0:
                F[in_] -= iv
                J[in_, ib] -= 1.0
                J[ib, in_] -= 1.0
            F[ib] += (vp - vn) - v_val

        # 5. Current sources
        for isrc in self.isources:
            if source_overrides and isrc.name in source_overrides:
                i_val = float(source_overrides[isrc.name])
            else:
                i_val = isrc.waveform.dc_value() if mode == "steady" else isrc.waveform(t)
            i_val *= source_scale
            ip = node_idx.get(isrc.n_pos, -1)
            in_ = node_idx.get(isrc.n_neg, -1)
            if ip >= 0:
                F[ip] += i_val
            if in_ >= 0:
                F[in_] -= i_val

        # 6. Compact Shockley diodes
        for d in self.diodes:
            va = self._v_of(x, node_idx, d.n_anode)
            vc = self._v_of(x, node_idx, d.n_cathode)
            vd = va - vc
            curr, g_d = d.eval_iv(vd)
            if mode != "steady" and c0 > 0.0 and d.c_j > 0.0 and diode_hist is not None:
                curr += d.c_j * (c0 * vd - diode_hist[d.name])
                g_d += c0 * d.c_j
            ia = node_idx.get(d.n_anode, -1)
            ic = node_idx.get(d.n_cathode, -1)
            if ia >= 0:
                F[ia] += curr
                J[ia, ia] += g_d
                if ic >= 0:
                    J[ia, ic] -= g_d
            if ic >= 0:
                F[ic] -= curr
                J[ic, ic] += g_d
                if ia >= 0:
                    J[ic, ia] -= g_d

        # 7. Compact BSIM4 elements
        for m in self.bsim4_elements:
            vd = self._v_of(x, node_idx, m.n_drain)
            vg = self._v_of(x, node_idx, m.n_gate)
            vs = self._v_of(x, node_idx, m.n_source)
            vb = self._v_of(x, node_idx, m.n_bulk)
            currs, Gm = m.eval_dc(vd, vg, vs, vb)
            m_nodes = [m.n_drain, m.n_gate, m.n_source, m.n_bulk]
            m_keys = ["drain", "gate", "source", "bulk"]
            for a in range(4):
                ia = node_idx.get(m_nodes[a], -1)
                if ia < 0:
                    continue
                F[ia] += currs[m_keys[a]]
                for b in range(4):
                    ib = node_idx.get(m_nodes[b], -1)
                    if ib >= 0:
                        J[ia, ib] += Gm[a, b]

        # 8. TCAD Drift-Diffusion devices (Two-Level Newton Schur-complement stamp)
        dev_i_tot: dict[str, dict[str, float]] = {}
        dev_i_cond: dict[str, dict[str, float]] = {}
        dev_i_disp: dict[str, dict[str, float]] = {}
        all_dev_ok = True

        for td in self.tcad_devices:
            biases = {c: self._v_of(x, node_idx, td.nodes[c]) for c in td.contact_names}
            ev = td.evaluate(biases, mode=mode, dt=dt, method=method, dt_prev=dt_prev)
            if not ev.converged:
                all_dev_ok = False
                return F, J, dev_i_tot, dev_i_cond, dev_i_disp, False
            dev_i_tot[td.name] = ev.currents_total
            dev_i_cond[td.name] = ev.currents_cond
            dev_i_disp[td.name] = ev.currents_disp
            G = ev.conductance
            for a, ca in enumerate(td.contact_names):
                ia = node_idx.get(td.nodes[ca], -1)
                if ia < 0:
                    continue
                F[ia] += ev.currents_total[ca]
                for b, cb in enumerate(td.contact_names):
                    ib = node_idx.get(td.nodes[cb], -1)
                    if ib >= 0:
                        J[ia, ib] += G[a, b]

        return F, J, dev_i_tot, dev_i_cond, dev_i_disp, all_dev_ok

    # ------------------------------------------------------------------
    # Outer Newton solver for a single DC point or transient step
    # ------------------------------------------------------------------
    def _solve_newton_stage(
        self,
        x_init: np.ndarray,
        node_names: list[str],
        node_idx: dict[str, int],
        branch_idx: dict[str, int],
        *,
        t: float,
        mode: str,
        dt: float = 0.0,
        method: str = "bdf1",
        dt_prev: float | None = None,
        source_scale: float = 1.0,
        source_overrides: Mapping[str, float] | None = None,
        cap_hist: Mapping[str, float] | None = None,
        ind_hist: Mapping[str, float] | None = None,
        diode_hist: Mapping[str, float] | None = None,
        c0: float = 0.0,
    ) -> tuple[np.ndarray, dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, dict[str, float]], bool, int, float]:
        x = x_init.copy()
        n_v = len(node_names)
        cfg = self.config

        dev_i_tot: dict[str, dict[str, float]] = {}
        dev_i_cond: dict[str, dict[str, float]] = {}
        dev_i_disp: dict[str, dict[str, float]] = {}
        res_norm = float("inf")

        for it in range(1, cfg.max_newton_iter + 1):
            F, J, dev_i_tot, dev_i_cond, dev_i_disp, dev_ok = self._assemble_mna(
                x,
                node_names,
                node_idx,
                branch_idx,
                t=t,
                mode=mode,
                dt=dt,
                method=method,
                dt_prev=dt_prev,
                source_scale=source_scale,
                source_overrides=source_overrides,
                cap_hist=cap_hist,
                ind_hist=ind_hist,
                diode_hist=diode_hist,
                c0=c0,
            )
            if not dev_ok:
                return x, dev_i_tot, dev_i_cond, dev_i_disp, False, it, res_norm

            res_v = float(np.max(np.abs(F[:n_v]))) if n_v > 0 else 0.0
            res_b = float(np.max(np.abs(F[n_v:]))) if F.size > n_v else 0.0
            res_norm = max(res_v, res_b)

            i_scale = max(
                1.0e-12,
                float(np.max(np.abs(x[n_v:]))) if F.size > n_v else 0.0,
                max((abs(v) for d in dev_i_tot.values() for v in d.values()), default=0.0),
            )
            i_tol_eff = cfg.i_tol + cfg.rel_tol * i_scale

            try:
                dx = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                dx = np.linalg.lstsq(J, -F, rcond=None)[0]

            if not np.all(np.isfinite(dx)):
                return x, dev_i_tot, dev_i_cond, dev_i_disp, False, it, res_norm

            dv_max = float(np.max(np.abs(dx[:n_v]))) if n_v > 0 else 0.0
            if dv_max < cfg.v_tol and res_v < i_tol_eff and res_b < cfg.v_tol:
                x = x + dx
                if dv_max > 1e-12 and self.tcad_devices:
                    F_fin, _, dev_i_tot, dev_i_cond, dev_i_disp, dev_ok = self._assemble_mna(
                        x,
                        node_names,
                        node_idx,
                        branch_idx,
                        t=t,
                        mode=mode,
                        dt=dt,
                        method=method,
                        dt_prev=dt_prev,
                        source_scale=source_scale,
                        source_overrides=source_overrides,
                        cap_hist=cap_hist,
                        ind_hist=ind_hist,
                        diode_hist=diode_hist,
                        c0=c0,
                    )
                    if dev_ok:
                        res_norm = float(np.max(np.abs(F_fin))) if F_fin.size else 0.0
                return x, dev_i_tot, dev_i_cond, dev_i_disp, True, it, res_norm

            alpha = 1.0
            has_nonlin = bool(self.tcad_devices or self.diodes or self.bsim4_elements)
            if has_nonlin and dv_max > cfg.max_dv_step:
                alpha = cfg.max_dv_step / dv_max

            x = x + alpha * dx

        return x, dev_i_tot, dev_i_cond, dev_i_disp, False, cfg.max_newton_iter, res_norm

    # ------------------------------------------------------------------
    # Public Analyses: DC Operating Point, DC Sweep, Transient
    # ------------------------------------------------------------------
    def solve_dc(
        self,
        *,
        source_overrides: Mapping[str, float] | None = None,
        x_init: np.ndarray | None = None,
        commit_devices: bool = True,
    ) -> DCResult:
        """Solve the DC operating point of the mixed-mode circuit."""
        t0 = time.perf_counter()
        node_names, node_idx, branch_names, branch_idx = self._build_index()
        n_tot = len(node_names) + len(branch_names)

        for td in self.tcad_devices:
            if not td._initialized:
                td.initialize_equilibrium()

        if x_init is not None:
            x0 = x_init.copy()
        else:
            x0 = np.zeros(n_tot, dtype=np.float64)
            for n, val in self._node_ic.items():
                if n in node_idx:
                    x0[node_idx[n]] = val

        x, dev_i, _, _, ok, nit, res_norm = self._solve_newton_stage(
            x0,
            node_names,
            node_idx,
            branch_idx,
            t=0.0,
            mode="steady",
            source_scale=1.0,
            source_overrides=source_overrides,
        )

        if not ok and self.config.source_step_n > 1:
            for td in self.tcad_devices:
                td.reset_trial_to_committed()
            x_s = np.zeros(n_tot, dtype=np.float64)
            total_it = nit
            n_st = self.config.source_step_n
            ok_step = True
            for k in range(1, n_st + 1):
                sc = k / n_st
                x_s, dev_i, _, _, ok_k, nit_k, res_norm = self._solve_newton_stage(
                    x_s,
                    node_names,
                    node_idx,
                    branch_idx,
                    t=0.0,
                    mode="steady",
                    source_scale=sc,
                    source_overrides=source_overrides,
                )
                total_it += nit_k
                if not ok_k:
                    ok_step = False
                    break
            if ok_step:
                x, ok, nit = x_s, True, total_it

        if ok and commit_devices:
            for td in self.tcad_devices:
                td.commit_dc_state()

        nv = {n: float(x[node_idx[n]]) for n in node_names}
        bc = {b: float(x[branch_idx[b]]) for b in branch_names}
        return DCResult(
            node_voltages=nv,
            branch_currents=bc,
            device_currents=dev_i,
            converged=ok,
            outer_iters=nit,
            residual_norm=res_norm,
            wall_time_s=time.perf_counter() - t0,
        )

    def dc_sweep(self, source_name: str, values: Sequence[float] | np.ndarray) -> DCSweepResult:
        """Sweep a DC voltage or current source across values with warm-starting."""
        t0 = time.perf_counter()
        vals = np.asarray(values, dtype=np.float64)
        valid_names = {v.name for v in self.vsources} | {i.name for i in self.isources}
        if source_name not in valid_names:
            raise ValueError(f"Source {source_name!r} not found in circuit (available: {sorted(valid_names)})")

        node_names, node_idx, branch_names, branch_idx = self._build_index()
        n_pts = vals.size
        nv_out = {n: np.zeros(n_pts, dtype=np.float64) for n in node_names}
        bc_out = {b: np.zeros(n_pts, dtype=np.float64) for b in branch_names}
        dev_out = {
            td.name: {c: np.zeros(n_pts, dtype=np.float64) for c in td.contact_names}
            for td in self.tcad_devices
        }
        pt_ok: list[bool] = []
        x_prev: np.ndarray | None = None

        for idx, sval in enumerate(vals):
            dc = self.solve_dc(source_overrides={source_name: float(sval)}, x_init=x_prev, commit_devices=True)
            pt_ok.append(dc.converged)
            if dc.converged:
                x_prev = np.array(
                    [dc.node_voltages[n] for n in node_names] + [dc.branch_currents[b] for b in branch_names],
                    dtype=np.float64,
                )
            for n in node_names:
                nv_out[n][idx] = dc.node_voltages[n]
            for b in branch_names:
                bc_out[b][idx] = dc.branch_currents[b]
            for td in self.tcad_devices:
                if td.name in dc.device_currents:
                    for c in td.contact_names:
                        dev_out[td.name][c][idx] = dc.device_currents[td.name][c]

        return DCSweepResult(
            source_name=source_name,
            sweep_values=vals,
            node_voltages=nv_out,
            branch_currents=bc_out,
            device_currents=dev_out,
            converged=all(pt_ok),
            point_converged=pt_ok,
            wall_time_s=time.perf_counter() - t0,
        )

    def solve_transient(
        self,
        t_end: float,
        dt: float,
        *,
        method: Literal["bdf1", "bdf2", "trapezoidal"] = "bdf2",
        adaptive: bool = True,
        dt_min: float | None = None,
        dt_max: float | None = None,
        max_steps: int = 5000,
        initialize_dc: bool = True,
    ) -> MixedTransientResult:
        """Run a coupled mixed-mode transient simulation from t=0 to t=t_end."""
        t_wall0 = time.perf_counter()
        if t_end <= 0.0 or dt <= 0.0:
            raise ValueError("t_end and dt must be > 0")
        if method not in ("bdf1", "bdf2", "trapezoidal"):
            raise ValueError(f"Unsupported method {method!r}; expected bdf1, bdf2, or trapezoidal")

        node_names, node_idx, branch_names, branch_idx = self._build_index()
        n_tot = len(node_names) + len(branch_names)

        if initialize_dc:
            dc0 = self.solve_dc(commit_devices=True)
            if not dc0.converged:
                raise RuntimeError("Mixed-mode transient: initial DC operating point failed to converge")
            x = np.array(
                [dc0.node_voltages[n] for n in node_names] + [dc0.branch_currents[b] for b in branch_names],
                dtype=np.float64,
            )
            dev_i_tot_0 = dc0.device_currents
            dev_i_cond_0 = {k: dict(v) for k, v in dc0.device_currents.items()}
            dev_i_disp_0 = {td.name: {c: 0.0 for c in td.contact_names} for td in self.tcad_devices}
        else:
            x = np.zeros(n_tot, dtype=np.float64)
            for n, val in self._node_ic.items():
                if n in node_idx:
                    x[node_idx[n]] = val
            for td in self.tcad_devices:
                if not td._initialized:
                    td.initialize_equilibrium()
                biases = {c: self._v_of(x, node_idx, td.nodes[c]) for c in td.contact_names}
                ev = td.evaluate(biases, mode="steady")
                if not ev.converged:
                    raise RuntimeError(f"Device {td.name} failed to initialize at IC biases")
                td.commit_dc_state()
            dev_i_tot_0 = {td.name: {c: 0.0 for c in td.contact_names} for td in self.tcad_devices}
            dev_i_cond_0 = {td.name: {c: 0.0 for c in td.contact_names} for td in self.tcad_devices}
            dev_i_disp_0 = {td.name: {c: 0.0 for c in td.contact_names} for td in self.tcad_devices}

        vc_comm = {c.name: (c.ic if (not initialize_dc and c.ic is not None) else self._v_of(x, node_idx, c.n_pos) - self._v_of(x, node_idx, c.n_neg)) for c in self.capacitors}
        il_comm = {l.name: (l.ic if (not initialize_dc and l.ic is not None) else float(x[branch_idx[l.name]])) for l in self.inductors}
        vd_comm = {d.name: self._v_of(x, node_idx, d.n_anode) - self._v_of(x, node_idx, d.n_cathode) for d in self.diodes}

        vc_prev: dict[str, float] | None = None
        il_prev: dict[str, float] | None = None
        vd_prev: dict[str, float] | None = None

        dvc_dt_comm = {c.name: 0.0 for c in self.capacitors}
        dil_dt_comm = {l.name: 0.0 for l in self.inductors}
        dvd_dt_comm = {d.name: 0.0 for d in self.diodes}

        bp_set: set[float] = set()
        for v in self.vsources:
            bp_set.update(v.waveform.breakpoints(0.0, t_end))
        for i in self.isources:
            bp_set.update(i.waveform.breakpoints(0.0, t_end))
        breakpoints = sorted(bp_set)
        bp_idx = 0

        t_list = [0.0]
        nv_hist = {n: [float(x[node_idx[n]])] for n in node_names}
        bc_hist = {b: [float(x[branch_idx[b]])] for b in branch_names}
        di_tot_hist = {td.name: {c: [dev_i_tot_0[td.name][c]] for c in td.contact_names} for td in self.tcad_devices}
        di_cond_hist = {td.name: {c: [dev_i_cond_0[td.name][c]] for c in td.contact_names} for td in self.tcad_devices}
        di_disp_hist = {td.name: {c: [dev_i_disp_0[td.name][c]] for c in td.contact_names} for td in self.tcad_devices}

        h_min = float(dt_min) if dt_min is not None else min(dt * 1e-4, 1e-15)
        h_max = float(dt_max) if dt_max is not None else dt
        h_cur = min(dt, h_max, t_end)
        dt_prev: float | None = None
        just_hit_bp = True

        t_cur = 0.0
        n_steps = 0
        n_rejected = 0
        total_outer_iters = 0
        overall_ok = True

        while t_cur < t_end - 1e-15 * max(1.0, t_end) and n_steps < max_steps:
            while bp_idx < len(breakpoints) and breakpoints[bp_idx] <= t_cur + 1e-15 * max(1.0, t_end):
                bp_idx += 1
            next_bp = breakpoints[bp_idx] if bp_idx < len(breakpoints) else t_end

            h = min(h_cur, h_max)
            hit_bp = False
            if t_cur + h >= next_bp - 1e-15 * max(1.0, next_bp):
                h = next_bp - t_cur
                hit_bp = True
            if h <= 0.0:
                break

            if method == "bdf1":
                step_method = "bdf1"
            elif method == "bdf2":
                step_method = "bdf1" if (vc_prev is None or dt_prev is None or just_hit_bp) else "bdf2"
            else:
                step_method = "bdf1" if just_hit_bp else "trapezoidal"

            if step_method == "bdf1":
                c0 = 1.0 / h
                cap_h = {c.name: c0 * vc_comm[c.name] for c in self.capacitors}
                ind_h = {l.name: c0 * il_comm[l.name] for l in self.inductors}
                dio_h = {d.name: c0 * vd_comm[d.name] for d in self.diodes}
            elif step_method == "trapezoidal":
                c0 = 2.0 / h
                cap_h = {c.name: c0 * vc_comm[c.name] + dvc_dt_comm[c.name] for c in self.capacitors}
                ind_h = {l.name: c0 * il_comm[l.name] + dil_dt_comm[l.name] for l in self.inductors}
                dio_h = {d.name: c0 * vd_comm[d.name] + dvd_dt_comm[d.name] for d in self.diodes}
            else:
                assert dt_prev is not None and vc_prev is not None and il_prev is not None and vd_prev is not None
                r = h / dt_prev
                c0 = (1.0 + 2.0 * r) / ((1.0 + r) * h)
                c1 = (1.0 + r) / h
                c2 = (r * r) / ((1.0 + r) * h)
                cap_h = {c.name: c1 * vc_comm[c.name] - c2 * vc_prev[c.name] for c in self.capacitors}
                ind_h = {l.name: c1 * il_comm[l.name] - c2 * il_prev[l.name] for l in self.inductors}
                dio_h = {d.name: c1 * vd_comm[d.name] - c2 * vd_prev[d.name] for d in self.diodes}

            t_next = t_cur + h
            x_next, di_tot, di_cond, di_disp, ok, nit, _ = self._solve_newton_stage(
                x,
                node_names,
                node_idx,
                branch_idx,
                t=t_next,
                mode="implicit",
                dt=h,
                method=step_method,
                dt_prev=dt_prev,
                cap_hist=cap_h,
                ind_hist=ind_h,
                diode_hist=dio_h,
                c0=c0,
            )
            total_outer_iters += nit

            if not ok:
                n_rejected += 1
                for td in self.tcad_devices:
                    td.reset_trial_to_committed()
                if not adaptive or h * 0.5 < h_min:
                    overall_ok = False
                    break
                h_cur = 0.5 * h
                continue

            vc_new = {c.name: self._v_of(x_next, node_idx, c.n_pos) - self._v_of(x_next, node_idx, c.n_neg) for c in self.capacitors}
            il_new = {l.name: float(x_next[branch_idx[l.name]]) for l in self.inductors}
            vd_new = {d.name: self._v_of(x_next, node_idx, d.n_anode) - self._v_of(x_next, node_idx, d.n_cathode) for d in self.diodes}

            dvc_dt_comm = {c.name: c0 * vc_new[c.name] - cap_h[c.name] for c in self.capacitors}
            dil_dt_comm = {l.name: c0 * il_new[l.name] - ind_h[l.name] for l in self.inductors}
            dvd_dt_comm = {d.name: c0 * vd_new[d.name] - dio_h[d.name] for d in self.diodes}

            vc_prev = dict(vc_comm)
            il_prev = dict(il_comm)
            vd_prev = dict(vd_comm)

            vc_comm = vc_new
            il_comm = il_new
            vd_comm = vd_new

            for td in self.tcad_devices:
                td.commit_transient_step(h, step_method, dt_prev)

            x = x_next
            t_cur = t_next
            dt_prev = h
            just_hit_bp = hit_bp
            n_steps += 1

            t_list.append(t_cur)
            for n in node_names:
                nv_hist[n].append(float(x[node_idx[n]]))
            for b in branch_names:
                bc_hist[b].append(float(x[branch_idx[b]]))
            for td in self.tcad_devices:
                for c in td.contact_names:
                    di_tot_hist[td.name][c].append(di_tot[td.name][c])
                    di_cond_hist[td.name][c].append(di_cond[td.name][c])
                    di_disp_hist[td.name][c].append(di_disp[td.name][c])

            if adaptive and not hit_bp:
                if nit <= 4:
                    h_cur = min(h_max, h * 1.4)
                elif nit >= 12:
                    h_cur = max(h_min, h * 0.7)

        return MixedTransientResult(
            time=np.asarray(t_list, dtype=np.float64),
            node_voltages={n: np.asarray(v, dtype=np.float64) for n, v in nv_hist.items()},
            branch_currents={b: np.asarray(v, dtype=np.float64) for b, v in bc_hist.items()},
            device_currents={
                dn: {c: np.asarray(v, dtype=np.float64) for c, v in d.items()}
                for dn, d in di_tot_hist.items()
            },
            device_currents_cond={
                dn: {c: np.asarray(v, dtype=np.float64) for c, v in d.items()}
                for dn, d in di_cond_hist.items()
            },
            device_currents_disp={
                dn: {c: np.asarray(v, dtype=np.float64) for c, v in d.items()}
                for dn, d in di_disp_hist.items()
            },
            method=method,
            converged=overall_ok,
            n_steps=n_steps,
            n_rejected=n_rejected,
            total_outer_iters=total_outer_iters,
            wall_time_s=time.perf_counter() - t_wall0,
        )


def circuit(name: str = "circuit", config: MixedModeConfig | None = None) -> Circuit:
    """Create a new mixed-mode Circuit (Blender-style fluent API)."""
    return Circuit(name=name, config=config)
