"""SymPy-based user-defined symbolic equation and automatic derivative API.

SPDX-License-Identifier: Apache-2.0

Inspired by DEVSIM's symbolic model & automatic differentiation architecture
(Copyright 2013--2026 DEVSIM LLC, Apache-2.0, src/AutoEquation/NodeExprModel.cc,
EdgeExprModel.cc, ExprEquation.cc). Implemented cleanly in Python with SymPy.

Users define custom recombination models R(psi, n, p), space-charge / trap
models rho_q(psi, n, p), or edge transport models F(psi_u, psi_v, n_u, n_v, ...)
as SymPy expressions or strings. Exact analytical partial derivatives are
derived automatically via sympy.diff and compiled to vectorized NumPy callables
for direct assembly into the Newton-Raphson Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable
import numpy as np
import sympy as sp

STATE_VARS_NODE = ("psi", "n", "p")
STATE_VARS_EDGE = ("psi_u", "psi_v", "n_u", "n_v", "p_u", "p_v", "d")


def _as_array(val: Any, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(shape, float(arr), dtype=np.float64)
    if arr.shape != shape:
        return np.broadcast_to(arr, shape).astype(np.float64, copy=False)
    return arr


@dataclass
class SymbolicNodeModel:
    """User-defined nodal physics model f(psi, n, p; params) with exact auto-derivatives.

    Parameters
    ----------
    name : str
        Human-readable model name.
    expression : str | sympy.Expr
        Symbolic expression in terms of state variables (psi, n, p) and any
        named parameters in params.
    params : dict[str, float | np.ndarray]
        Parameter values (scalars or per-semiconductor-node arrays).
    kind : str
        "recombination" (units cm^-3/s, added to continuity R) or
        "charge" (units cm^-3, signed number density added to Poisson p - n + Nd - Na + charge).
    """

    name: str
    expression: str | sp.Expr
    params: dict[str, float | np.ndarray] = field(default_factory=dict)
    kind: str = "recombination"

    expr: sp.Expr = field(init=False)
    param_names: tuple[str, ...] = field(init=False)
    d_psi_expr: sp.Expr = field(init=False)
    d_n_expr: sp.Expr = field(init=False)
    d_p_expr: sp.Expr = field(init=False)
    _fn_val: Callable[..., Any] = field(init=False, repr=False)
    _fn_dpsi: Callable[..., Any] = field(init=False, repr=False)
    _fn_dn: Callable[..., Any] = field(init=False, repr=False)
    _fn_dp: Callable[..., Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind not in ("recombination", "charge"):
            raise ValueError(f"Unsupported SymbolicNodeModel kind: {self.kind!r}")
        state_syms = {v: sp.Symbol(v, real=True) for v in STATE_VARS_NODE}
        self.param_names = tuple(sorted(self.params.keys()))
        param_syms = {k: sp.Symbol(k, real=True) for k in self.param_names}
        local_dict = {**state_syms, **param_syms}

        if isinstance(self.expression, str):
            self.expr = sp.sympify(self.expression, locals=local_dict)
        else:
            self.expr = self.expression

        unknown = self.expr.free_symbols - set(local_dict.values())
        if unknown:
            names = ", ".join(sorted(str(s) for s in unknown))
            raise ValueError(f"SymbolicNodeModel {self.name!r} has unbound symbols: {names}")

        self.d_psi_expr = sp.diff(self.expr, state_syms["psi"])
        self.d_n_expr = sp.diff(self.expr, state_syms["n"])
        self.d_p_expr = sp.diff(self.expr, state_syms["p"])

        arg_syms = [state_syms[v] for v in STATE_VARS_NODE] + [param_syms[k] for k in self.param_names]
        self._fn_val = sp.lambdify(arg_syms, self.expr, modules="numpy")
        self._fn_dpsi = sp.lambdify(arg_syms, self.d_psi_expr, modules="numpy")
        self._fn_dn = sp.lambdify(arg_syms, self.d_n_expr, modules="numpy")
        self._fn_dp = sp.lambdify(arg_syms, self.d_p_expr, modules="numpy")

    def evaluate(
        self,
        psi: np.ndarray,
        n: np.ndarray,
        p: np.ndarray,
        extra_params: dict[str, float | np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (f, df/dpsi, df/dn, df/dp) as float64 arrays matching psi.shape."""
        psi_a = np.asarray(psi, dtype=np.float64)
        n_a = np.asarray(n, dtype=np.float64)
        p_a = np.asarray(p, dtype=np.float64)
        shape = psi_a.shape

        pvals = []
        for k in self.param_names:
            val = extra_params[k] if (extra_params and k in extra_params) else self.params[k]
            pvals.append(val)

        args = [psi_a, n_a, p_a, *pvals]
        f_val = _as_array(self._fn_val(*args), shape)
        df_dpsi = _as_array(self._fn_dpsi(*args), shape)
        df_dn = _as_array(self._fn_dn(*args), shape)
        df_dp = _as_array(self._fn_dp(*args), shape)
        return f_val, df_dpsi, df_dn, df_dp


@dataclass
class SymbolicEdgeModel:
    """User-defined edge model g(psi_u, psi_v, n_u, n_v, p_u, p_v, d; params) with auto-derivatives."""

    name: str
    expression: str | sp.Expr
    params: dict[str, float | np.ndarray] = field(default_factory=dict)

    expr: sp.Expr = field(init=False)
    param_names: tuple[str, ...] = field(init=False)
    deriv_exprs: dict[str, sp.Expr] = field(init=False)
    _fn_val: Callable[..., Any] = field(init=False, repr=False)
    _fn_derivs: dict[str, Callable[..., Any]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        state_syms = {v: sp.Symbol(v, real=True) for v in STATE_VARS_EDGE}
        self.param_names = tuple(sorted(self.params.keys()))
        param_syms = {k: sp.Symbol(k, real=True) for k in self.param_names}
        local_dict = {**state_syms, **param_syms}

        self.expr = sp.sympify(self.expression, locals=local_dict) if isinstance(self.expression, str) else self.expression
        unknown = self.expr.free_symbols - set(local_dict.values())
        if unknown:
            names = ", ".join(sorted(str(s) for s in unknown))
            raise ValueError(f"SymbolicEdgeModel {self.name!r} has unbound symbols: {names}")

        arg_syms = [state_syms[v] for v in STATE_VARS_EDGE] + [param_syms[k] for k in self.param_names]
        self._fn_val = sp.lambdify(arg_syms, self.expr, modules="numpy")
        self.deriv_exprs = {}
        self._fn_derivs = {}
        for v in ("psi_u", "psi_v", "n_u", "n_v", "p_u", "p_v"):
            de = sp.diff(self.expr, state_syms[v])
            self.deriv_exprs[v] = de
            self._fn_derivs[v] = sp.lambdify(arg_syms, de, modules="numpy")

    def evaluate(
        self,
        psi_u: np.ndarray,
        psi_v: np.ndarray,
        n_u: np.ndarray,
        n_v: np.ndarray,
        p_u: np.ndarray,
        p_v: np.ndarray,
        d: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Evaluate edge value and exact partial derivatives wrt endpoint state variables."""
        shape = np.asarray(d, dtype=np.float64).shape
        args = [psi_u, psi_v, n_u, n_v, p_u, p_v, d] + [self.params[k] for k in self.param_names]
        val = _as_array(self._fn_val(*args), shape)
        derivs = {k: _as_array(fn(*args), shape) for k, fn in self._fn_derivs.items()}
        return val, derivs


def symbolic_srh_model(
    ni: float | np.ndarray,
    tau_n: float | np.ndarray,
    tau_p: float | np.ndarray,
    name: str = "symbolic_srh",
) -> SymbolicNodeModel:
    """Create a SymbolicNodeModel for standard Shockley-Read-Hall recombination."""
    return SymbolicNodeModel(
        name=name,
        expression="(n * p - ni**2) / (tau_p * (n + ni) + tau_n * (p + ni))",
        params={"ni": ni, "tau_n": tau_n, "tau_p": tau_p},
        kind="recombination",
    )


def symbolic_auger_model(
    ni: float | np.ndarray,
    C_n: float | np.ndarray,
    C_p: float | np.ndarray,
    name: str = "symbolic_auger",
) -> SymbolicNodeModel:
    """Create a SymbolicNodeModel for band-to-band Auger recombination."""
    return SymbolicNodeModel(
        name=name,
        expression="(C_n * n + C_p * p) * (n * p - ni**2)",
        params={"ni": ni, "C_n": C_n, "C_p": C_p},
        kind="recombination",
    )


def symbolic_acceptor_trap_charge_model(
    N_t: float | np.ndarray,
    n1: float | np.ndarray,
    p1: float | np.ndarray,
    sigma_ratio: float = 1.0,
    name: str = "symbolic_acceptor_trap",
) -> SymbolicNodeModel:
    """Steady-state SRH acceptor trap charge density (-N_t * f_t) [cm^-3] for Poisson RHS.

    f_t = (sigma_ratio * n + p1) / (sigma_ratio * (n + n1) + (p + p1)).
    Useful for custom buffer/hot-electron trapping experiments without editing solver code.
    """
    return SymbolicNodeModel(
        name=name,
        expression="-N_t * (sigma_ratio * n + p1) / (sigma_ratio * (n + n1) + p + p1)",
        params={"N_t": N_t, "n1": n1, "p1": p1, "sigma_ratio": sigma_ratio},
        kind="charge",
    )
