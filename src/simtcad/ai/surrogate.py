"""Gaussian Process surrogate model & Expected Improvement (EI) Bayesian optimization."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import erf


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


class GaussianProcessSurrogate:
    """Pure NumPy/SciPy isotropic RBF Gaussian Process for fast TCAD parameter-space screening."""

    def __init__(self, length_scale: float = 0.35, noise: float = 1e-6) -> None:
        self.length_scale = float(length_scale)
        self.noise = float(noise)
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._cho: tuple[np.ndarray, bool] | None = None
        self._alpha: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        sqdist = np.sum(A * A, axis=1, keepdims=True) + np.sum(B * B, axis=1) - 2.0 * (A @ B.T)
        sqdist = np.maximum(sqdist, 0.0)
        return np.exp(-0.5 * sqdist / (self.length_scale ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit GP on normalized inputs X in [0, 1]^d and scalar objective values y (to minimize)."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y = np.asarray(y, dtype=np.float64).ravel()
        self._X = X
        self._y_mean = float(np.mean(y))
        self._y_std = float(np.std(y)) if np.std(y) > 1e-12 else 1.0
        y_norm = (y - self._y_mean) / self._y_std
        self._y = y_norm

        K = self._kernel(X, X) + (self.noise + 1e-8) * np.eye(X.shape[0])
        self._cho = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._cho, y_norm)

    def predict(self, X_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return posterior (mean, std) in original y units."""
        if self._X is None or self._cho is None or self._alpha is None:
            raise RuntimeError("GaussianProcessSurrogate must be fitted before predict().")
        Xq = np.atleast_2d(np.asarray(X_query, dtype=np.float64))
        K_s = self._kernel(Xq, self._X)
        mu_norm = K_s @ self._alpha
        v = cho_solve(self._cho, K_s.T)
        var_norm = np.maximum(1.0 - np.sum(K_s.T * v, axis=0), 1e-12)
        return self._y_mean + self._y_std * mu_norm, self._y_std * np.sqrt(var_norm)

    def propose_next(
        self,
        bounds: list[tuple[float, float]],
        n_candidates: int = 512,
        seed: int = 42,
    ) -> np.ndarray:
        """Select next candidate point in original coordinates by maximizing Expected Improvement."""
        rng = np.random.default_rng(seed)
        d = len(bounds)
        cand_norm = rng.random((n_candidates, d))
        mu, sigma = self.predict(cand_norm)
        y_best = float(np.min(self._y_mean + self._y_std * self._y)) if self._y is not None else 0.0
        imp = y_best - mu
        z = imp / np.maximum(sigma, 1e-12)
        ei = imp * _norm_cdf(z) + sigma * _norm_pdf(z)
        best_norm = cand_norm[int(np.argmax(ei))]
        low = np.array([b[0] for b in bounds], dtype=np.float64)
        high = np.array([b[1] for b in bounds], dtype=np.float64)
        return low + best_norm * (high - low)
