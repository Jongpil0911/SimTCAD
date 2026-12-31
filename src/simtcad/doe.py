"""Design of Experiments (DOE), Response Surface Modeling, Global Sensitivity, and Pareto Optimization.

Clean-room implementation from published statistical literature:
- M. D. McKay, R. J. Beckman, and W. J. Conover, "A comparison of three methods
  for selecting values of input variables in the analysis of output from a computer
  code," Technometrics, vol. 21, no. 2, pp. 239-245, 1979 (Latin Hypercube Sampling).
- G. E. P. Box and K. B. Wilson, "On the experimental attainment of optimum
  conditions," J. R. Stat. Soc. B, vol. 13, no. 1, pp. 1-45, 1951 (CCD / RSM).
- A. Saltelli et al., "Variance based sensitivity analysis of model output. Design
  and estimator for the total sensitivity index," Comput. Phys. Commun., vol. 181,
  no. 2, pp. 259-270, 2010 (Jansen Sobol index estimator).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Mapping, Sequence
import numpy as np


@dataclass(frozen=True)
class ParamSpec:
    """Parameter bounds for DOE sampling."""

    name: str
    low: float
    high: float
    log_scale: bool = False

    def from_unit(self, u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=float)
        if self.log_scale:
            return np.exp(np.log(self.low) + u_arr * (np.log(self.high) - np.log(self.low)))
        return self.low + u_arr * (self.high - self.low)

    def to_coded(self, x: np.ndarray) -> np.ndarray:
        """Map physical values to coded coordinates z in [-1, 1]."""
        x_arr = np.asarray(x, dtype=float)
        if self.log_scale:
            lo, hi = np.log(self.low), np.log(self.high)
            return 2.0 * (np.log(x_arr) - lo) / (hi - lo) - 1.0
        return 2.0 * (x_arr - self.low) / (self.high - self.low) - 1.0


def _specs_from_bounds(bounds: Sequence[ParamSpec] | Mapping[str, tuple[float, float]]) -> list[ParamSpec]:
    if isinstance(bounds, Mapping):
        return [ParamSpec(k, float(v[0]), float(v[1])) for k, v in bounds.items()]
    return list(bounds)


def full_factorial(
    bounds: Sequence[ParamSpec] | Mapping[str, tuple[float, float]],
    levels: int | Sequence[int] = 3,
) -> tuple[list[str], np.ndarray]:
    """Generate a full factorial design matrix of shape (N, d)."""
    specs = _specs_from_bounds(bounds)
    d = len(specs)
    lvls = [levels] * d if isinstance(levels, int) else list(levels)
    if len(lvls) != d:
        raise ValueError("levels length must match number of parameters")
    axes = [np.linspace(0.0, 1.0, max(int(L), 2)) for L in lvls]
    u_grid = np.array(list(product(*axes)), dtype=float)
    X = np.column_stack([s.from_unit(u_grid[:, j]) for j, s in enumerate(specs)])
    return [s.name for s in specs], X


def latin_hypercube(
    bounds: Sequence[ParamSpec] | Mapping[str, tuple[float, float]],
    n_samples: int,
    seed: int = 42,
    maximin_iters: int = 20,
) -> tuple[list[str], np.ndarray]:
    """Stratified Latin Hypercube Sampling (McKay et al. 1979) with maximin selection."""
    specs = _specs_from_bounds(bounds)
    d = len(specs)
    rng = np.random.default_rng(seed)

    def _one_lhs() -> np.ndarray:
        u = np.empty((n_samples, d), dtype=float)
        for j in range(d):
            perm = rng.permutation(n_samples)
            u[:, j] = (perm + rng.random(n_samples)) / n_samples
        return u

    best_u = _one_lhs()
    best_min_dist = _min_pairwise_dist(best_u)
    for _ in range(max(maximin_iters - 1, 0)):
        cand = _one_lhs()
        md = _min_pairwise_dist(cand)
        if md > best_min_dist:
            best_u = cand
            best_min_dist = md

    X = np.column_stack([s.from_unit(best_u[:, j]) for j, s in enumerate(specs)])
    return [s.name for s in specs], X


def _min_pairwise_dist(U: np.ndarray) -> float:
    if len(U) < 2:
        return 0.0
    diff = U[:, None, :] - U[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(dist2, np.inf)
    return float(np.sqrt(np.min(dist2)))


def central_composite(
    bounds: Sequence[ParamSpec] | Mapping[str, tuple[float, float]],
    face_centered: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Box-Wilson Central Composite Design (CCD) for quadratic response surfaces."""
    specs = _specs_from_bounds(bounds)
    d = len(specs)
    # Factorial corners in [-1, 1]^d
    corners = np.array(list(product([-1.0, 1.0], repeat=d)), dtype=float)
    alpha = 1.0 if face_centered else float(len(corners) ** 0.25)
    # Axial star points scaled into [-1, 1]
    axial_rows = []
    for j in range(d):
        p_pos = np.zeros(d)
        p_neg = np.zeros(d)
        p_pos[j] = 1.0
        p_neg[j] = -1.0
        axial_rows.extend([p_pos, p_neg])
    axial = np.array(axial_rows, dtype=float)
    if not face_centered:
        corners = corners / alpha
    center = np.zeros((1, d), dtype=float)
    Z = np.vstack([corners, axial, center])
    U = 0.5 * (Z + 1.0)
    X = np.column_stack([s.from_unit(U[:, j]) for j, s in enumerate(specs)])
    return [s.name for s in specs], X


def sobol_samples(
    bounds: Sequence[ParamSpec] | Mapping[str, tuple[float, float]],
    n_samples: int,
    seed: int = 42,
) -> tuple[list[str], np.ndarray]:
    """Quasi-random Sobol sequence samples in parameter bounds."""
    from scipy.stats import qmc

    specs = _specs_from_bounds(bounds)
    sampler = qmc.Sobol(d=len(specs), scramble=True, seed=seed)
    u = sampler.random(n_samples)
    X = np.column_stack([s.from_unit(u[:, j]) for j, s in enumerate(specs)])
    return [s.name for s in specs], X


class QuadraticRSM:
    """Second-order polynomial Response Surface Model on coded coordinates z in [-1, 1]^d."""

    def __init__(self, bounds: Sequence[ParamSpec] | Mapping[str, tuple[float, float]], ridge: float = 0.0) -> None:
        self.specs = _specs_from_bounds(bounds)
        self.d = len(self.specs)
        self.ridge = float(ridge)
        self.beta_: np.ndarray | None = None
        self.term_names_: list[str] = []
        self.r2_: float = 0.0
        self.rmse_: float = 0.0

    def _design_matrix(self, X: np.ndarray) -> np.ndarray:
        Z = np.column_stack([s.to_coded(X[:, j]) for j, s in enumerate(self.specs)])
        cols = [np.ones(len(X), dtype=float)]
        names = ["1"]
        for i in range(self.d):
            cols.append(Z[:, i])
            names.append(self.specs[i].name)
        for i in range(self.d):
            for j in range(i, self.d):
                cols.append(Z[:, i] * Z[:, j])
                names.append(f"{self.specs[i].name}*{self.specs[j].name}" if i != j else f"{self.specs[i].name}^2")
        self.term_names_ = names
        return np.column_stack(cols)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuadraticRSM":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        Phi = self._design_matrix(X_arr)
        if self.ridge > 0.0:
            p = Phi.shape[1]
            reg = self.ridge * np.eye(p)
            reg[0, 0] = 0.0
            self.beta_ = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y_arr)
        else:
            self.beta_, *_ = np.linalg.lstsq(Phi, y_arr, rcond=None)
        y_hat = Phi @ self.beta_
        ss_res = float(np.sum((y_arr - y_hat) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        self.r2_ = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        self.rmse_ = float(np.sqrt(ss_res / max(len(y_arr), 1)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.beta_ is None:
            raise RuntimeError("QuadraticRSM must be fit before calling predict().")
        Phi = self._design_matrix(np.asarray(X, dtype=float))
        return Phi @ self.beta_

    def main_effects(self) -> dict[str, float]:
        """Return linear coded-coordinate main-effect coefficients per parameter."""
        if self.beta_ is None:
            raise RuntimeError("QuadraticRSM must be fit first.")
        return {self.specs[i].name: float(self.beta_[1 + i]) for i in range(self.d)}


@dataclass
class SobolIndices:
    """First-order (S1) and total-effect (ST) Sobol global sensitivity indices."""

    names: list[str]
    S1: dict[str, float]
    ST: dict[str, float]
    n_evals: int


def sobol_sensitivity(
    fn: Callable[[np.ndarray], np.ndarray],
    bounds: Sequence[ParamSpec] | Mapping[str, tuple[float, float]],
    n_base: int = 1024,
    seed: int = 42,
) -> SobolIndices:
    """Compute Sobol S1 and ST sensitivity indices via Saltelli (2010) / Jansen estimator.

    fn accepts an array X of shape (N, d) and returns y of shape (N,).
    """
    from scipy.stats import qmc

    specs = _specs_from_bounds(bounds)
    d = len(specs)
    sampler = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    U = sampler.random(n_base)
    A_u = U[:, :d]
    B_u = U[:, d:]

    A = np.column_stack([s.from_unit(A_u[:, j]) for j, s in enumerate(specs)])
    B = np.column_stack([s.from_unit(B_u[:, j]) for j, s in enumerate(specs)])

    yA = np.asarray(fn(A), dtype=float)
    yB = np.asarray(fn(B), dtype=float)
    var_y = float(np.var(np.concatenate([yA, yB]), ddof=1))
    if var_y <= 0.0:
        z = {s.name: 0.0 for s in specs}
        return SobolIndices([s.name for s in specs], z, dict(z), 2 * n_base)

    S1: dict[str, float] = {}
    ST: dict[str, float] = {}
    for j, s in enumerate(specs):
        AB_j = A.copy()
        AB_j[:, j] = B[:, j]
        yAB_j = np.asarray(fn(AB_j), dtype=float)
        # Saltelli (2010) Table 2: S1 via yB*(yAB_j - yA), ST via Jansen 0.5*mean((yA - yAB_j)^2)
        s1_j = float(np.mean(yB * (yAB_j - yA)) / var_y)
        st_j = float(0.5 * np.mean((yA - yAB_j) ** 2) / var_y)
        S1[s.name] = s1_j
        ST[s.name] = st_j

    return SobolIndices([s.name for s in specs], S1, ST, (d + 2) * n_base)


def pareto_front(
    objectives: np.ndarray,
    minimize: Sequence[bool] | None = None,
) -> np.ndarray:
    """Return sorted indices of non-dominated Pareto-optimal points.

    objectives: shape (N, M) array of M objectives for N candidates.
    minimize: sequence of M booleans (True = minimize, False = maximize; default all True).
    """
    Y = np.asarray(objectives, dtype=float)
    if Y.ndim != 2 or len(Y) == 0:
        return np.array([], dtype=int)
    n, m = Y.shape
    min_flags = [True] * m if minimize is None else list(minimize)
    signs = np.array([1.0 if f else -1.0 for f in min_flags], dtype=float)
    Z = Y * signs[None, :]  # Convert all objectives to minimization

    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # Point j dominates i if Z[j] <= Z[i] in all dims and < in at least one
        dom = np.all(Z <= Z[i], axis=1) & np.any(Z < Z[i], axis=1)
        if np.any(dom):
            is_pareto[i] = False
    idx = np.flatnonzero(is_pareto)
    # Sort by first objective ascending
    order = np.argsort(Z[idx, 0])
    return idx[order]
