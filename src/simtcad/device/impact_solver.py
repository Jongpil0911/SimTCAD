"""Couple impact ionization into the 2D drift-diffusion Newton solver.

The generation rate on a semiconductor edge is

    G = (alpha_n |J_n| + alpha_p |J_p|) / q ,

with the ionization coefficients evaluated at the field component along the
edge, i.e. along the carrier current on a tensor-product mesh (or at the
quasi-Fermi-level gradient when ``driving_force='grad_quasi_fermi'``).

Integration into the existing solver
------------------------------------
To keep this feature in new files (so it merges cleanly with the GaN work on
``main``, which rewrites ``solver2d.py``), the avalanche term is injected at
runtime instead of editing the Newton loop:

* ``numpy.concatenate`` is wrapped inside the ``solver2d`` module. When the
  coupled residual ``F = [F_psi, F_n, F_p]`` is assembled, the caller's frame
  holds the edge currents and the state, so the avalanche source is added to
  ``F_n`` / ``F_p`` in place.
* ``scipy.sparse.coo_matrix`` is wrapped the same way. When the Jacobian is
  assembled, the analytic derivatives of the avalanche source are appended.

Both hooks only act when the calling frame is ``DeviceSolver2D.solve_bias``
and the solver instance carries an ``_impact_model``.  Sign convention of the
solver residuals: ``F_n -= q V R`` and ``F_p += q V R`` for recombination R,
so generation enters with the opposite sign.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from scipy import sparse

from simtcad.constants import Q_E
from simtcad.device import solver2d as _s2d
from simtcad.device.impact import ImpactIonizationModel
from simtcad.device.physics import bernoulli

_ORIG_CONCAT = np.concatenate
_ORIG_COO = sparse.coo_matrix
_INSTALLED = False


def _caller_solver(frame_depth: int = 2) -> tuple[Any, dict] | None:
    fr = sys._getframe(frame_depth)
    # The GaN-convergence refactor moved the Newton loop body of solve_bias into
    # _solve_bias_once (solve_bias now only dispatches Newton / PTC attempts), so
    # accept both frame names; otherwise avalanche generation is silently skipped.
    if fr.f_code.co_name not in ("solve_bias", "_solve_bias_once"):
        return None
    self = fr.f_locals.get("self")
    if self is None or getattr(self, "_impact_model", None) is None:
        return None
    return self, fr.f_locals


def _edge_currents(self: Any, L: dict) -> dict[str, np.ndarray]:
    """Recompute SG edge currents and derivatives from the frame state."""
    psi, n, p = L["psi"], L["n"], L["p"]
    vt = self.V_T
    eu, ev, ed, ew = self.si_edge_u, self.si_edge_v, self.si_edge_d, self.si_edge_w
    ew_n = getattr(self, 'si_edge_w_n', ew)
    ew_p = getattr(self, 'si_edge_w_p', ew)
    mob = self._edge_mobilities(psi)
    mu_n_e, mu_p_e = mob[0], mob[1]
    dVn = getattr(self, "si_edge_dVn", None)
    dVp = getattr(self, "si_edge_dVp", None)
    dpsi = psi[ev] - psi[eu]
    dn_pot = dpsi + (dVn if dVn is not None else 0.0)
    dp_pot = dpsi + (dVp if dVp is not None else 0.0)
    delta_n = dn_pot / vt
    delta_p = dp_pot / vt
    Bpn, Bmn = bernoulli(delta_n), bernoulli(-delta_n)
    Bpp, Bmp = bernoulli(delta_p), bernoulli(-delta_p)
    kn = ew_n * Q_E * mu_n_e * vt / ed
    kp = ew_p * Q_E * mu_p_e * vt / ed
    In = kn * (Bpn * n[ev] - Bmn * n[eu])
    Ip = kp * (Bpp * p[eu] - Bmp * p[ev])
    # Bernoulli derivative B'(x) = B(x) (1/x - 1/(1-exp(-x)))... use module function
    from simtcad.device.physics import bernoulli_deriv

    dIn_dd = kn * (bernoulli_deriv(delta_n) * n[ev] + bernoulli_deriv(-delta_n) * n[eu])
    dIp_dd = kp * (bernoulli_deriv(delta_p) * p[eu] + bernoulli_deriv(-delta_p) * p[ev])
    return dict(
        eu=eu, ev=ev, ed=ed, ew=ew, In=In, Ip=Ip,
        dIn_dpsi_v=dIn_dd / vt, dIp_dpsi_v=dIp_dd / vt,
        dIn_dn_v=kn * Bpn, dIn_dn_u=-kn * Bmn,
        dIp_dp_u=kp * Bpp, dIp_dp_v=-kp * Bmp,
        En=dn_pot / ed, Ep=dp_pot / ed, Epsi=dpsi / ed,
        vt=vt,
    )


def _quasi_fermi_drive(self: Any, c: dict, n: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """|grad phi_n| and |grad phi_p| along edges from SG currents.

    J_n = q mu_n n_eff E_drive  =>  |d phi_n| = vt |n_v B+ - n_u B-| / n_avg
    (Scharfetter-Gummel consistent estimate of the quasi-Fermi drop).
    """
    eu, ev, ed = c["eu"], c["ev"], c["ed"]
    vt = c["vt"]
    n_u, n_v = np.maximum(n[eu], 1e-200), np.maximum(n[ev], 1e-200)
    p_u, p_v = np.maximum(p[eu], 1e-200), np.maximum(p[ev], 1e-200)
    # Use current magnitude divided by q mu; recover from In / kn = B+ n_v - B- n_u
    # Simpler robust estimate: difference of quasi-Fermi potentials computed from
    # carrier densities and band edges: phi_n = psi_c - vt ln(n/ni).
    dphi_n = c["En"] * ed - vt * np.log(n_v / n_u)
    dphi_p = c["Ep"] * ed + vt * np.log(p_v / p_u)
    return np.abs(dphi_n) / ed, np.abs(dphi_p) / ed


def _current_magnitudes(self: Any, c: dict) -> tuple[np.ndarray, np.ndarray]:
    """Vector magnitude of the electron/hole current density at each edge.

    The longitudinal component is the edge current divided by the dual width.
    The transverse component is the average of the perpendicular semiconductor
    edges incident on the two end nodes.  Using |J| (rather than the edge
    component) makes G = alpha |J| / q correct for current flowing diagonally,
    while each edge is assigned half of its dual area so that the horizontal and
    vertical edge sets together integrate to the semiconductor area.
    """
    eu, ev, ew = c["eu"], c["ev"], c["ew"]
    nx = self.mesh.nx
    horiz = (eu // nx) == (ev // nx)
    w = np.where(ew > 0.0, ew, 1.0)
    jn = c["In"] / w
    jp = c["Ip"] / w
    cache = getattr(self, "_impact_transverse", None)
    if cache is None or cache[0] != eu.size:
        inc_h: list[list[int]] = [[] for _ in range(self.n_nodes)]
        inc_v: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for e in range(eu.size):
            tgt = inc_h if horiz[e] else inc_v
            tgt[eu[e]].append(e)
            tgt[ev[e]].append(e)
        cache = (eu.size, inc_h, inc_v, horiz)
        self._impact_transverse = cache
    _, inc_h, inc_v, horiz = cache

    def transverse(j):
        out = np.zeros_like(j)
        for e in range(eu.size):
            perp = inc_v if horiz[e] else inc_h
            vals = [j[k] for k in perp[eu[e]]] + [j[k] for k in perp[ev[e]]]
            if vals:
                out[e] = float(np.mean(vals))
        return out

    tn = transverse(jn)
    tp = transverse(jp)
    return np.hypot(jn, tn), np.hypot(jp, tp)


def avalanche_edge_terms(self: Any, L: dict, jacobian: bool) -> dict[str, Any]:
    """Compute nodal avalanche generation integrals and (optionally) derivatives."""
    model: ImpactIonizationModel = self._impact_model
    c = _edge_currents(self, L)
    n, p = L["n"], L["p"]
    if model.driving_force == "grad_quasi_fermi":
        En, Ep = _quasi_fermi_drive(self, c, n, p)
    else:
        En, Ep = np.abs(c["En"]), np.abs(c["Ep"])
    an, ap, dan, dap = model.coefficients(En, Ep)
    ew, ed = c["ew"], c["ed"]
    # |J| * edge_volume, edge_volume = ew * d / 2 (horizontal + vertical edges each tile the area)
    absIn = np.abs(c["In"])
    absIp = np.abs(c["Ip"])
    half_vol = 0.5 * ew * ed
    # generation integral over edge volume: G * vol = (an |In| + ap |Ip|) / q * (d/2)
    gen_e = (an * absIn + ap * absIp) * ed / Q_E   # [1/(cm s)] * cm^2 -> integrated rate per cm depth
    gen_e = gen_e * model.scale
    n_nodes = self.n_nodes
    g_node = np.zeros(n_nodes)
    np.add.at(g_node, c["eu"], 0.5 * gen_e)
    np.add.at(g_node, c["ev"], 0.5 * gen_e)
    out: dict[str, Any] = dict(g_node=g_node, gen_edge=gen_e, alpha_n=an, alpha_p=ap, c=c)
    if not jacobian:
        return out

    sgn_n = np.sign(c["In"])
    sgn_p = np.sign(c["Ip"])
    eu, ev, ed = c["eu"], c["ev"], c["ed"]
    z = np.zeros_like(ed)
    # driving-force derivatives: dF/d(psi_v), dF/dn_u, dF/dn_v (electrons) and holes
    if model.driving_force == "grad_quasi_fermi":
        # dphi_n = (psi_v - psi_u) - vt ln(n_v/n_u);  dphi_p = (psi_v - psi_u) + vt ln(p_v/p_u)
        vt = c["vt"]
        n_u, n_v = np.maximum(n[eu], 1e-200), np.maximum(n[ev], 1e-200)
        p_u, p_v = np.maximum(p[eu], 1e-200), np.maximum(p[ev], 1e-200)
        dphi_n = c["En"] * ed - vt * np.log(n_v / n_u)
        dphi_p = c["Ep"] * ed + vt * np.log(p_v / p_u)
        sFn = np.sign(dphi_n) / ed
        sFp = np.sign(dphi_p) / ed
        dEn_dpsi_v = sFn
        dEp_dpsi_v = sFp
        dEn_dn_u = sFn * vt / n_u
        dEn_dn_v = -sFn * vt / n_v
        dEp_dp_u = -sFp * vt / p_u
        dEp_dp_v = sFp * vt / p_v
    else:
        dEn_dpsi_v = np.sign(c["En"]) / ed
        dEp_dpsi_v = np.sign(c["Ep"]) / ed
        dEn_dn_u = dEn_dn_v = dEp_dp_u = dEp_dp_v = z

    k = ed * model.scale / Q_E  # factor converting coefficient*current to gen integral
    absIn = np.abs(c["In"])
    absIp = np.abs(c["Ip"])
    # d gen_e / d psi_v
    dge_dpsi_v = k * (dan * dEn_dpsi_v * absIn + dap * dEp_dpsi_v * absIp
                      + an * sgn_n * c["dIn_dpsi_v"] + ap * sgn_p * c["dIp_dpsi_v"])
    dge_dn_u = k * (an * sgn_n * c["dIn_dn_u"] + dan * dEn_dn_u * absIn)
    dge_dn_v = k * (an * sgn_n * c["dIn_dn_v"] + dan * dEn_dn_v * absIn)
    dge_dp_u = k * (ap * sgn_p * c["dIp_dp_u"] + dap * dEp_dp_u * absIp)
    dge_dp_v = k * (ap * sgn_p * c["dIp_dp_v"] + dap * dEp_dp_v * absIp)
    out.update(dge_dpsi_v=dge_dpsi_v, dge_dn_u=dge_dn_u, dge_dn_v=dge_dn_v,
               dge_dp_u=dge_dp_u, dge_dp_v=dge_dp_v)
    return out


def _scaling(self: Any, L: dict) -> tuple[float, Any, Any, bool]:
    vt = self.V_T
    Ns = self.N_scale
    hetero = bool(getattr(self, "is_hetero", False))
    mu_ref = getattr(self, "ref_mat", None)
    mu_n0 = mu_ref.mu_n0 if mu_ref is not None else self.mat.mu_n0
    D_ref = max(mu_n0 * vt, 1.0)
    s_cont = 1.0 / (Q_E * D_ref * Ns)
    si_nodes = self.si_nodes
    if hetero:
        col_n = np.maximum(L["n"][si_nodes], 1e-200)
        col_p = np.maximum(L["p"][si_nodes], 1e-200)
    else:
        col_n = Ns
        col_p = Ns
    return s_cont, col_n, col_p, hetero


def _hook_concatenate(arrays, *args, **kwargs):
    res = _ORIG_CONCAT(arrays, *args, **kwargs)
    if args or kwargs or not isinstance(arrays, (list, tuple)) or len(arrays) != 3:
        return res
    hit = _caller_solver()
    if hit is None:
        return res
    self, L = hit
    F_n, F_p = arrays[1], arrays[2]
    # Heterostructure solves rebuild the residual array after changing the
    # contact residuals. The same carrier arrays already contain avalanche
    # generation, so do not add it a second time.
    applied = getattr(self, "_impact_applied", None)
    if applied is not None and applied[0] is F_n and applied[1] is F_p:
        return res
    try:
        terms = avalanche_edge_terms(self, L, jacobian=False)
    except Exception as exc:  # pragma: no cover - defensive
        self._impact_error = repr(exc)
        return res
    s_cont = _scaling(self, L)[0]
    si = self.si_nodes
    g = terms["g_node"][si]
    F_n += s_cont * Q_E * g
    F_p -= s_cont * Q_E * g
    self._impact_last_gen = terms
    self._impact_applied = (F_n, F_p)
    # re-apply Dirichlet rows are already set before concatenation; ohmic rows were
    # overwritten, so undo generation there.
    ohm = self.ohmic_node_mask[si]
    F_n[ohm] -= s_cont * Q_E * g[ohm]
    F_p[ohm] += s_cont * Q_E * g[ohm]
    res = _ORIG_CONCAT([arrays[0], F_n, F_p])
    return res


def _hook_coo(arg=None, *args, **kwargs):
    hit = None
    if isinstance(arg, tuple) and len(arg) == 2 and "shape" in kwargs:
        hit = _caller_solver()
    J = _ORIG_COO(arg, *args, **kwargs) if arg is not None else _ORIG_COO(*args, **kwargs)
    if hit is None:
        return J
    self, L = hit
    shape = kwargs.get("shape")
    if shape is None or tuple(shape) != (self.n_dof, self.n_dof):
        return J
    try:
        terms = avalanche_edge_terms(self, L, jacobian=True)
    except Exception as exc:  # pragma: no cover
        self._impact_error = repr(exc)
        return J
    s_cont, col_n, col_p, hetero = _scaling(self, L)
    c = terms["c"]
    eu, ev = c["eu"], c["ev"]
    n_nodes, n_si = self.n_nodes, self.n_si
    off_n = n_nodes
    off_p = n_nodes + n_si
    eu_si = self.node_to_si[eu]
    ev_si = self.node_to_si[ev]
    vt = self.V_T
    Ns = self.N_scale

    # column scaling of carrier unknowns
    if hetero:
        cn_u, cn_v = col_n[eu_si], col_n[ev_si]
        cp_u, cp_v = col_p[eu_si], col_p[ev_si]
    else:
        cn_u = cn_v = cp_u = cp_v = Ns

    # each endpoint row receives half of the edge generation derivative
    base = 0.5 * s_cont * Q_E
    dpsi_v = base * terms["dge_dpsi_v"] * vt
    dn_u = base * terms["dge_dn_u"] * cn_u
    dn_v = base * terms["dge_dn_v"] * cn_v
    dp_u = base * terms["dge_dp_u"] * cp_u
    dp_v = base * terms["dge_dp_v"] * cp_v

    rows, cols, vals = [], [], []

    def add(r, cc, v):
        rows.append(np.asarray(r))
        cols.append(np.asarray(cc))
        vals.append(np.broadcast_to(np.asarray(v, dtype=float), np.shape(r)))

    ohmic = self.ohmic_node_mask
    for end_node, end_si in ((eu, eu_si), (ev, ev_si)):
        for off, sign in ((off_n, +1.0), (off_p, -1.0)):
            r = off + end_si
            # F_n gets +q*g  => dF/dx += ...; F_p gets -q*g => sign -
            add(r, ev, sign * dpsi_v)
            add(r, eu, -sign * dpsi_v)
            add(r, off_n + eu_si, sign * dn_u)
            add(r, off_n + ev_si, sign * dn_v)
            add(r, off_p + eu_si, sign * dp_u)
            add(r, off_p + ev_si, sign * dp_v)

    rows_a = _ORIG_CONCAT(rows)
    cols_a = _ORIG_CONCAT(cols)
    vals_a = _ORIG_CONCAT(vals)
    # drop contributions to Dirichlet rows (they are identity rows)
    dir_rows = np.zeros(self.n_dof, dtype=bool)
    dir_psi = np.where(self.psi_dirichlet_mask)[0]
    dir_rows[dir_psi] = True
    ohm_si = np.where(self.ohmic_node_mask[self.si_nodes])[0]
    dir_rows[off_n + ohm_si] = True
    dir_rows[off_p + ohm_si] = True
    keep = ~dir_rows[rows_a]
    extra = _ORIG_COO((vals_a[keep], (rows_a[keep], cols_a[keep])), shape=shape)
    return (J + extra).tocoo()


def install_hooks() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _s2d.np.concatenate = _hook_concatenate
    _s2d.sparse.coo_matrix = _hook_coo
    _INSTALLED = True


def solver_impact_material(solver: Any) -> str:
    """Infer the impact-ionization material family from the device regions."""
    for m in (getattr(solver, "region_materials", None) or {}).values():
        if not getattr(m, "is_semiconductor", False):
            continue
        name = str(getattr(m, "name", "")).lower().replace("-", "").replace("_", "")
        if name in ("gan", "pgan", "ngan", "aln", "algan") or (name.startswith("al") and name.endswith("n")):
            return "GaN"
        if "sic" in name:
            return "SiC"
    return "Si"


def resolve_impact_material(solver: Any, material: str | None) -> str:
    """Use the device material unless the caller explicitly selects one."""
    if material is None or str(material).lower() == "auto":
        return solver_impact_material(solver)
    return material


def enable_impact_ionization(
    solver: Any,
    model: ImpactIonizationModel | str = "van_overstraeten",
    material: str = "auto",
    driving_force: str = "grad_quasi_fermi",
) -> ImpactIonizationModel:
    """Attach an impact-ionization model to an existing DeviceSolver2D."""
    if getattr(solver, "_rust_solver", None) is not None:
        raise ValueError("impact ionization requires the Python DeviceSolver2D; the Rust engine does not include avalanche generation")
    install_hooks()
    if isinstance(model, str):
        model = ImpactIonizationModel(name=model, material=resolve_impact_material(solver, material), T=solver.mat.T,
                                      driving_force=driving_force)
    solver._impact_model = model
    return model


def disable_impact_ionization(solver: Any) -> None:
    solver._impact_model = None
