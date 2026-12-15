"""Federated statistics used by every method: quantile normalisation, feature filtering, backgrounds.

Only aggregate statistics cross the client boundary (quantiles, sums, outer products, centroids);
each function documents what a client would send.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.cluster import KMeans


class QuantileNormal:
    """(FedLENS) Client-wise per-feature quantiles, averaged by window counts, then Phi^{-1}."""

    def __init__(self, n_quantiles: int = 101):
        self.levels = np.linspace(0.0, 1.0, n_quantiles)
        self.Q = None

    def fit(self, client_X: list[np.ndarray]) -> "QuantileNormal":
        # client sends: quantiles (n_q x D) and its window count
        qs = np.stack([np.quantile(X, self.levels, axis=0) for X in client_X])
        w = np.array([len(X) for X in client_X], float)
        Q = np.tensordot(w / w.sum(), qs, axes=1)
        Q = np.maximum.accumulate(Q, axis=0)
        Q = Q + 1e-9 * np.arange(len(self.levels))[:, None]      # strict monotonicity for interp
        self.Q = Q
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        eps = 0.5 / (len(self.levels) * 50)
        U = np.empty_like(X, dtype=np.float64)
        for j in range(X.shape[1]):
            U[:, j] = np.interp(X[:, j], self.Q[:, j], self.levels)
        return norm.ppf(np.clip(U, eps, 1 - eps))


def pooled_moments(client_X: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact pooled mean and covariance from client sums (client sends n, sum x, sum x x^T)."""
    n = sum(len(X) for X in client_X)
    s1 = sum(X.sum(0) for X in client_X)
    s2 = sum(X.T @ X for X in client_X)
    mu = s1 / n
    cov = s2 / n - np.outer(mu, mu)
    return mu, cov, n


def select_features(client_X: list[np.ndarray], corr_threshold: float) -> np.ndarray:
    """(FedLENS) Drop zero-variance features, then one of every |corr| > threshold pair."""
    _, cov, _ = pooled_moments(client_X)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    keep = sd > 1e-8
    idx = np.where(keep)[0]
    C = cov[np.ix_(idx, idx)] / np.outer(sd[idx], sd[idx])
    selected = []
    for a in range(len(idx)):
        if all(abs(C[a, b]) <= corr_threshold for b in selected):
            selected.append(a)
    return idx[selected]


def federated_background(client_X: list[np.ndarray], n_points: int, client_max: int,
                         rng: np.random.Generator) -> np.ndarray:
    """(FedLENS) Client k-means centroids, then size-weighted k-means of all centroids at the server."""
    cents, weights = [], []
    for X in client_X:
        if len(X) > client_max:
            X = X[rng.choice(len(X), client_max, replace=False)]
        k = min(n_points, len(X))
        km = KMeans(k, n_init=4, random_state=int(rng.integers(1 << 30))).fit(X)
        cents.append(km.cluster_centers_)
        weights.append(np.bincount(km.labels_, minlength=k))
    C = np.vstack(cents)
    w = np.concatenate(weights).astype(float)
    km = KMeans(min(n_points, len(C)), n_init=8, random_state=int(rng.integers(1 << 30)))
    km.fit(C, sample_weight=w)
    return km.cluster_centers_


def federated_fuzzy_cmeans(client_X: list[np.ndarray], n_centres: int, m: float, rounds: int,
                           rng: np.random.Generator, client_max: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Federated fuzzy c-means (Fed-SHAP background). Clients send sum_u^m x and sum_u^m per centre.

    Returns centres and their normalised total memberships (used as background weights).
    """
    data = [X if len(X) <= client_max else X[rng.choice(len(X), client_max, replace=False)] for X in client_X]
    allX = np.vstack(data)
    V = allX[rng.choice(len(allX), n_centres, replace=False)].copy()
    for _ in range(rounds):
        num = np.zeros_like(V)
        den = np.zeros(n_centres)
        for X in data:
            d2 = ((X[:, None, :] - V[None]) ** 2).sum(-1) + 1e-12
            inv = d2 ** (-1.0 / (m - 1))
            U = inv / inv.sum(1, keepdims=True)
            Um = U ** m
            num += Um.T @ X
            den += Um.sum(0)
        V = num / den[:, None]
    return V, den / den.sum()


def sufficient_second_moment(R_list: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """Pooled uncentred second moment of residual vectors (client sends sum r r^T and n)."""
    n = sum(len(R) for R in R_list)
    S = sum(R.T @ R for R in R_list)
    return S / max(n, 1), n
