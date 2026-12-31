"""Couple local band-to-band and trap-assisted tunneling into DeviceSolver2D.

The tunneling term is a net recombination rate R_t on every semiconductor
node (negative = generation):

    R_t = S_BTBT(E) * D(n, p)  +  Gamma_TAT(E) * R_SRH(n, p)

with the local field E = |grad psi| at the node (``field='grad_psi'``) or the
largest edge-parallel field among the edges incident on the node
(``field='path'``, the field along the mesh direction closest to the
tunneling path).  S_BTBT is the Kane form A E^P exp(-B/E) or the Schenk
phonon-assisted form; D is the Hurkx statistical factor.

Residuals (solver sign convention: F_n -= q V R, F_p += q V R):

    F_n -= s_cont q V R_t ,   F_p += s_cont q V R_t

The full analytic Jacobian is assembled: dR_t/dpsi through the nodal field,
dR_t/dn and dR_t/dp through D and R_SRH.

Integration: two small hooks in ``DeviceSolver2D.solve_bias`` call
``apply_residual`` / ``apply_jacobian`` when the solver carries
``_tunneling_model``.  With tunneling disabled nothing changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Any

import numpy as np
from scipy import sparse

from simtcad.constants import Q_E
from simtcad.device.physics import srh_recombination_arrays
from simtcad.device.tunneling import (
    KANE_SI_DIRECT,
    KANE_SI_INDIRECT,
    HurkxTATParams,
    KaneParams,
    SchenkParams,
    hurkx_gamma,
    kane_rate,
    schenk_rate,
    statistical_factor,
)


@dataclass
class TunnelingModel:
    btbt: str | None = "kane_indirect"   # kane_indirect | kane_direct | schenk | None
    tat: bool = False
    field: str = "grad_psi"              # grad_psi | path
    kane: KaneParams | None = None
    schenk: SchenkParams = dc_field(default_factory=SchenkParams)
    tat_params: HurkxTATParams = dc_field(default_factory=HurkxTATParams)
    scale: float = 1.0
    T: float = 300.0

    def __post_init__(self) -> None:
        if isinstance(self.btbt, str):
            b = self.btbt.lower()
            if b in ("none", "off", ""):
                self.btbt = None
            elif b in ("kane", "hurkx", "band2band", "kane_indirect", "indirect"):
                self.btbt = "kane_indirect"
            elif b in ("kane_direct", "direct"):
                self.btbt = "kane_direct"
            elif b == "schenk":
                self.btbt = "schenk"
            else:
                raise ValueError(f"unknown BTBT model {self.btbt!r}")
        if self.kane is None:
            self.kane = KANE_SI_DIRECT if self.btbt == "kane_direct" else KANE_SI_INDIRECT
        if self.field not in ("grad_psi", "path"):
            raise ValueError("field must be 'grad_psi' or 'path'")

    @property
    def label(self) -> str:
        parts = []
        if self.btbt:
            parts.append(self.btbt)
        if self.tat:
            parts.append("hurkx_tat")
        return "+".join(parts) or "none"

    def prefactor(self, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.btbt is None:
            return np.zeros_like(E), np.zeros_like(E)
        if self.btbt == "schenk":
            return schenk_rate(E, self.schenk, self.T)
        return kane_rate(E, self.kane)


def enable_tunneling(
    solver: Any,
    btbt: str | None = "kane_indirect",
    tat: bool = False,
    field: str = "grad_psi",
    model: TunnelingModel | None = None,
    **kw: Any,
) -> TunnelingModel:
    """Attach a tunneling model to a DeviceSolver2D (Python engine)."""
    if getattr(solver, "_rust_solver", None) is not None:
        raise ValueError("tunneling requires the Python DeviceSolver2D engine")
    if model is None:
        model = TunnelingModel(btbt=btbt, tat=tat, field=field, T=float(solver.mat.T), **kw)
    solver._tunneling_model = model
    return model


def disable_tunneling(solver: Any) -> None:
    solver._tunneling_model = None


def _stencil(self: Any):
    """List of (node, edge, weight, component) for nodal field components."""
    cache = getattr(self, "_tunneling_stencil", None)
    if cache is not None:
        return cache
    eu, ev = self.si_edge_u, self.si_edge_v
    horiz = (eu // self.mesh.nx) == (ev // self.mesh.nx)
    cnt: dict[tuple[int, int], int] = {}
    for e in range(eu.size):
        c = 0 if horiz[e] else 1
        for nd in (int(eu[e]), int(ev[e])):
            cnt[(nd, c)] = cnt.get((nd, c), 0) + 1
    nd_l, e_l, w_l, c_l = [], [], [], []
    for e in range(eu.size):
        c = 0 if horiz[e] else 1
        for nd in (int(eu[e]), int(ev[e])):
            nd_l.append(nd)
            e_l.append(e)
            w_l.append(1.0 / cnt[(nd, c)])
            c_l.append(c)
    cache = (np.array(nd_l), np.array(e_l), np.array(w_l), np.array(c_l))
    self._tunneling_stencil = cache
    return cache


def nodal_field(self: Any, psi: np.ndarray):
    """|grad psi| at nodes from averaged signed edge fields."""
    eu, ev, ed = self.si_edge_u, self.si_edge_v, self.si_edge_d
    Ee = (psi[ev] - psi[eu]) / ed
    nd, e, w, c = _stencil(self)
    Ex = np.zeros(self.n_nodes)
    Ey = np.zeros(self.n_nodes)
    contrib = w * Ee[e]
    np.add.at(Ex, nd[c == 0], contrib[c == 0])
    np.add.at(Ey, nd[c == 1], contrib[c == 1])
    return np.hypot(Ex, Ey), Ex, Ey


def tunneling_terms(self: Any, psi: np.ndarray, n: np.ndarray, p: np.ndarray, jacobian: bool) -> dict:
    model: TunnelingModel = self._tunneling_model
    si = self.si_nodes
    eu, ev, ed = self.si_edge_u, self.si_edge_v, self.si_edge_d
    if model.field == "grad_psi":
        E_node, Ex, Ey = nodal_field(self, psi)
        E_si = E_node[si]
    else:
        Ee = np.abs((psi[ev] - psi[eu]) / ed)
        E_node = np.zeros(self.n_nodes)
        src = np.full(self.n_nodes, -1, dtype=np.int64)
        for e in range(eu.size):
            for ndx in (int(eu[e]), int(ev[e])):
                if Ee[e] > E_node[ndx]:
                    E_node[ndx] = Ee[e]
                    src[ndx] = e
        E_si = E_node[si]

    S, dS = model.prefactor(E_si)
    S = S * model.scale
    dS = dS * model.scale
    n_si, p_si, ni_si = n[si], p[si], self.node_ni[si]
    R = np.zeros_like(E_si)
    dR_dE = np.zeros_like(E_si)
    dR_dn = np.zeros_like(E_si)
    dR_dp = np.zeros_like(E_si)
    if model.btbt is not None:
        D, dD_dn, dD_dp = statistical_factor(n_si, p_si, ni_si)
        R += S * D
        dR_dE += dS * D
        dR_dn += S * dD_dn
        dR_dp += S * dD_dp
    G_tat = None
    if model.tat:
        G, dG = hurkx_gamma(E_si, model.tat_params, model.T)
        r_s, drn, drp = srh_recombination_arrays(n_si, p_si, ni_si, self.node_tau_n[si], self.node_tau_p[si])
        fac = G if self.config.enable_srh else 1.0 + G
        R += fac * r_s
        dR_dE += dG * r_s
        dR_dn += fac * drn
        dR_dp += fac * drp
        G_tat = G
    out = dict(R=R, E=E_si, S=S, gamma=G_tat)
    if not jacobian:
        return out

    if model.field == "grad_psi":
        nd, e, w, c = _stencil(self)
        Es = np.where(E_node > 0, E_node, 1.0)
        coef = np.where(c == 0, Ex[nd] / Es[nd], Ey[nd] / Es[nd]) * w / ed[e]
        si_of = self.node_to_si[nd]
        keep = si_of >= 0
        si_of, e, coef = si_of[keep], e[keep], coef[keep]
        rows = np.concatenate([si_of, si_of])
        cols = np.concatenate([ev[e], eu[e]])
        vals = np.concatenate([dR_dE[si_of] * coef, -dR_dE[si_of] * coef])
        out["dR_dpsi"] = (rows, cols, vals)
    else:
        rows, cols, vals = [], [], []
        for k, ndx in enumerate(si):
            e = src[ndx]
            if e < 0:
                continue
            sgn = np.sign(psi[ev[e]] - psi[eu[e]])
            cc = dR_dE[k] * sgn / ed[e]
            rows.extend((k, k))
            cols.extend((int(ev[e]), int(eu[e])))
            vals.extend((cc, -cc))
        out["dR_dpsi"] = (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64), np.array(vals))
    out["dR_dn"] = dR_dn
    out["dR_dp"] = dR_dp
    return out


def _scaling(self: Any, n: np.ndarray, p: np.ndarray):
    vt = self.V_T
    Ns = self.N_scale
    mu_ref = getattr(self, "ref_mat", None)
    mu_n0 = mu_ref.mu_n0 if mu_ref is not None else self.mat.mu_n0
    s_cont = 1.0 / (Q_E * max(mu_n0 * vt, 1.0) * Ns)
    si = self.si_nodes
    if bool(getattr(self, "is_hetero", False)):
        return s_cont, np.maximum(n[si], 1e-200), np.maximum(p[si], 1e-200)
    return s_cont, Ns, Ns


def _vol(self: Any) -> np.ndarray:
    si = self.si_nodes
    if self.is_hetero:
        return np.minimum(self.vol_n[si], self.vol_p[si])
    return self.vol_semi[si]


def apply_residual(self: Any, psi, n, p, F_n, F_p) -> None:
    if getattr(self, "_tunneling_model", None) is None:
        return
    try:
        t = tunneling_terms(self, psi, n, p, jacobian=False)
    except Exception as exc:  # pragma: no cover
        self._tunneling_error = repr(exc)
        return
    s_cont = _scaling(self, n, p)[0]
    si = self.si_nodes
    add = s_cont * Q_E * _vol(self) * t["R"]
    add = np.where(self.ohmic_node_mask[si], 0.0, add)
    F_n -= add
    F_p += add
    self._tunneling_last = t


def apply_jacobian(self: Any, psi, n, p, J_csr):
    if getattr(self, "_tunneling_model", None) is None:
        return J_csr
    try:
        t = tunneling_terms(self, psi, n, p, jacobian=True)
    except Exception as exc:  # pragma: no cover
        self._tunneling_error = repr(exc)
        return J_csr
    s_cont, col_n, col_p = _scaling(self, n, p)
    si = self.si_nodes
    n_si = self.n_si
    n_nodes = self.n_nodes
    off_n = n_nodes
    off_p = n_nodes + n_si
    base = s_cont * Q_E * _vol(self)
    vt = self.V_T  # psi columns are scaled by vt (unknown psi/vt)
    idx = np.arange(n_si)
    rs, cs, vs = t["dR_dpsi"]
    rs = np.asarray(rs, dtype=np.int64)
    cn = col_n if np.isscalar(col_n) else col_n
    cp = col_p if np.isscalar(col_p) else col_p
    rows = np.concatenate([off_n + rs, off_p + rs, off_n + idx, off_n + idx, off_p + idx, off_p + idx])
    cols = np.concatenate([cs, cs, off_n + idx, off_p + idx, off_n + idx, off_p + idx])
    vals = np.concatenate([
        -base[rs] * vs * vt,
        +base[rs] * vs * vt,
        -base * t["dR_dn"] * cn,
        -base * t["dR_dp"] * cp,
        +base * t["dR_dn"] * cn,
        +base * t["dR_dp"] * cp,
    ])
    dir_rows = np.zeros(self.n_dof, dtype=bool)
    dir_rows[np.where(self.psi_dirichlet_mask)[0]] = True
    ohm_si = np.where(self.ohmic_node_mask[si])[0]
    dir_rows[off_n + ohm_si] = True
    dir_rows[off_p + ohm_si] = True
    keep = ~dir_rows[rows]
    extra = sparse.coo_matrix((vals[keep], (rows[keep], cols[keep])), shape=J_csr.shape).tocsr()
    return J_csr + extra
