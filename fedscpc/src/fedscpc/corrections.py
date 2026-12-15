"""FedLENS building blocks: neighbourhood synthesis and kernel-ridge residual correction."""
from __future__ import annotations

import math

import numpy as np


def synthesise(S: np.ndarray, sigma: float, M: int, rng: np.random.Generator) -> np.ndarray:
    """(FedLENS step 1) Jittered copies of support windows; for K >= 2, half are noisy convex blends."""
    K, D = S.shape
    Z = np.empty((M, D))
    for j in range(M):
        if K >= 2 and j % 2 == 1:
            a, b = rng.choice(K, 2, replace=False)
            lam = rng.uniform()
            Z[j] = lam * S[a] + (1 - lam) * S[b] + rng.normal(0, sigma / 3, D)
        else:
            Z[j] = S[rng.integers(K)] + rng.normal(0, sigma, D)
    return Z


def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0.0)


class KRRCorrection:
    """c(x) = k(e(x), E) (K_EE + lambda I)^{-1} R with Gaussian kernel, length-scale ell = c * sqrt(d).

    With a single c this is FedLENS-x/-h's validated correction; with a grid, c is chosen by the
    closed-form leave-one-out error (FedLENS-lite). c = 0 switches the correction off.
    LOO residuals (`self.loo`) are kept: SCPC uses them to estimate the prior error covariance.
    """

    def __init__(self, E: np.ndarray, R: np.ndarray, lam: float, c_grid):
        self.E, self.lam = E, lam
        d = E.shape[1]
        D2 = sqdist(E, E)
        n = len(E)
        best = None
        for c in c_grid:
            if c == 0:
                cand = (float((R ** 2).sum()), 0.0, np.zeros_like(R), R.copy())
            else:
                ell = c * math.sqrt(d)
                K = np.exp(-D2 / (2 * ell ** 2))
                A = np.linalg.solve(K + lam * np.eye(n), np.eye(n))
                H = K @ A
                loo = (R - H @ R) / np.maximum(1 - np.diag(H), 1e-12)[:, None]
                cand = (float((loo ** 2).sum()), ell, A @ R, loo)
            if best is None or cand[0] < best[0]:
                best = cand
        self.loo_sse, self.ell, self.alpha, self.loo = best
        self.c = 0.0 if self.ell == 0 else self.ell / math.sqrt(d)

    def __call__(self, Ex: np.ndarray) -> np.ndarray:
        if self.ell == 0:
            return np.zeros((len(Ex), self.alpha.shape[1]))
        return np.exp(-sqdist(Ex, self.E) / (2 * self.ell ** 2)) @ self.alpha

    def state_bytes(self, dtype_bytes: int = 4) -> int:
        return (self.E.size + self.alpha.size + 1) * dtype_bytes
