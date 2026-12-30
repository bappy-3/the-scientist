"""A Gaussian process: the rival that assumes no formula. If it predicts better
than every formula, the honest answer is that no known form fits."""
from __future__ import annotations

from typing import Tuple

import numpy as np


class Surrogate:
    relative = False

    def __init__(self, limits: np.ndarray, log_axes: np.ndarray):
        self.limits, self.log_axes = limits, log_axes

    def unit(self, X: np.ndarray) -> np.ndarray:
        out = np.empty_like(X)
        for i, (low, high) in enumerate(self.limits):
            if self.log_axes[i]:
                out[:, i] = np.log(X[:, i] / low) / np.log(high / low)
            else:
                out[:, i] = (X[:, i] - low) / (high - low)
        return out

    def _kernel(self, A, B, scales):
        gap = ((A[:, None, :] - B[None, :, :]) / scales) ** 2
        return np.exp(-0.5 * gap.sum(axis=2))

    def _evidence(self, U, z, scales, nugget):
        K = self._kernel(U, U, scales) + nugget * np.eye(len(z))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return np.inf, None, None, None
        a = np.linalg.solve(L.T, np.linalg.solve(L, z))
        amplitude = max(z @ a / len(z), 1e-12)
        return 0.5 * len(z) * np.log(amplitude) + np.log(np.diag(L)).sum(), L, a, amplitude

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "Surrogate":
        rng = np.random.default_rng(seed)
        U, d = self.unit(X), X.shape[1]
        best = (np.inf,)
        for log in ([False, True] if np.all(y > 0) and y.max() / y.min() > 10 else [False]):
            t = np.log(y) if log else y
            centre, spread = t.mean(), max(t.std(), 1e-12)
            z = (t - centre) / spread
            jacobian = np.log(y).sum() if log else 0.0
            extra = len(y) * np.log(spread) + jacobian
            local = (np.inf, None)
            for trial in range(90):
                if trial < 45 or local[1] is None:
                    h = np.concatenate([rng.uniform(np.log(0.1), np.log(8), d), [rng.uniform(np.log(1e-7), 0)]])
                else:
                    h = local[1] + rng.normal(0, 0.35, d + 1)
                h[:d] = np.clip(h[:d], np.log(0.05), np.log(50))
                h[d] = np.clip(h[d], np.log(1e-8), np.log(100))
                value, L, a, amplitude = self._evidence(U, z, np.exp(h[:d]), np.exp(h[d]))
                if value < local[0]:
                    local = (value, h, L, a, amplitude)
            if local[1] is not None and local[0] + extra < best[0]:
                best = (local[0] + extra, log, centre, spread) + local[1:]
        _, self.log, self.centre, self.spread_, h, self.L, self.a, self.amplitude = best
        self.U, self.scales, self.nugget = U, np.exp(h[:d]), np.exp(h[d])
        self.dof = max(len(y) - d - 2, 1)
        return self

    def predictive(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        k = self._kernel(self.unit(X), self.U, self.scales)
        mean = k @ self.a
        v = np.linalg.solve(self.L, k.T)
        var = self.amplitude * np.maximum(1 + self.nugget - (v ** 2).sum(axis=0), 1e-10)
        mean, sd = mean * self.spread_ + self.centre, np.sqrt(var) * self.spread_
        if self.log:
            mean = np.exp(np.clip(mean, -700, 700))
            sd = mean * sd
        return mean, sd

    def importance(self, pool: np.ndarray, seed: int = 0) -> np.ndarray:
        """Share of predicted variation lost when each variable is scrambled."""
        rng = np.random.default_rng(seed)
        base = self.predictive(pool)[0]
        out = []
        for i in range(pool.shape[1]):
            mixed = pool.copy()
            mixed[:, i] = rng.permutation(mixed[:, i])
            out.append(np.mean((self.predictive(mixed)[0] - base) ** 2))
        return np.array(out) / (2 * max(np.var(base), 1e-300))
