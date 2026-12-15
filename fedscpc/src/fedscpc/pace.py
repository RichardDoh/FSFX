"""PACE: Probe-Adaptive Correction of Explainers (amendment A7).

One Gaussian model per registered new type tau:

    phi*(x) ~ N( mu0(x), s(x) * Sigma_tau )  conditioned exactly on 1'phi = Delta(x),
    y_m(x)  = A_m phi + eta,  eta ~ N(0, diag(s2_m)),

where mu0 is the open-loop FedLENS mean (SCPC prior b), Sigma_tau the few-shot error covariance (Sig_b),
A_m the first m rows of ONE nested greedy A-optimal design, and s(x) an alert-specific uncertainty scale:
the Gaussian-process predictive variance of a unit-variance Gaussian kernel at the alert, computed in an
embedding e(.) (pre-registered: the explainer's last hidden layer), divided by the mean leave-one-out
predictive variance at the registration points P (the points at which Sigma_tau was estimated), so that
s = 1 reproduces Sigma_tau on average.

Because the posterior covariance does not depend on y, the number of probes is chosen BEFORE querying:

    m(x) = argmin_{m in menu} tr Sigma_post(m; s(x)) + kappa * m,

and kappa is set so the mean number of probes over a batch of alerts meets a budget (label-free).
m = 0 for every alert is the open-loop FedLENS mean; m = M for every alert with s = 1 is SCPC (prior b).

Closed forms (Sigma1 = efficiency-conditioned Sigma_tau, L = diag(s2)^-1/2, L A Sigma1 A' L = U diag(mu) U',
C = Sigma1 A' L U, c_i = ||C[:, i]||^2):
    tr Sigma_post(m; s) = s tr Sigma1 - sum_i s^2 c_i / (s mu_i + 1)
    G(s)                = C diag(s / (s mu_i + 1)) U' L
"""
from __future__ import annotations

import math

import numpy as np

from . import scpc as S


def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


class GPScale:
    """s(x) = v(x) / mean LOO variance at P, v(x) = 1 - k_xP (K + lam I)^-1 k_Px (unit-variance Gaussian kernel)."""

    def __init__(self, E: np.ndarray, lam: float, ell: float | None, s_clip=(0.05, 100.0)):
        self.E = np.asarray(E, float)
        n, d = self.E.shape
        D2 = _sqdist(self.E, self.E)
        if ell is None or ell <= 0:                       # median heuristic
            off = D2[np.triu_indices(n, 1)]
            ell = math.sqrt(max(np.median(off), 1e-12) / 2.0)
        self.ell, self.lam, self.clip = float(ell), float(lam), s_clip
        K = np.exp(-D2 / (2 * self.ell ** 2))
        self.Kinv = np.linalg.inv(K + self.lam * np.eye(n))
        loo_var = np.maximum(1.0 / np.diag(self.Kinv) - self.lam, 1e-6)   # noise-free LOO predictive variance
        self.v_ref = float(loo_var.mean())

    def variance(self, Ex: np.ndarray) -> np.ndarray:
        k = np.exp(-_sqdist(np.asarray(Ex, float), self.E) / (2 * self.ell ** 2))
        return np.clip(1.0 - np.einsum("ij,jk,ik->i", k, self.Kinv, k), 1e-6, 1.0)

    def __call__(self, Ex: np.ndarray) -> np.ndarray:
        return np.clip(self.variance(Ex) / self.v_ref, *self.clip)


class PACEState:
    """Per-type serving state. Built once at registration."""

    def __init__(self, Sigma: np.ndarray, cand_masks: np.ndarray, design: np.ndarray, s2: np.ndarray,
                 menu: list[int]):
        D = len(Sigma)
        _, S1, u, q = S.condition_efficiency(np.zeros((1, D)), Sigma, np.zeros(1))
        self.u_over_q = u / q
        self.trS1 = float(np.trace(S1))
        self.menu = sorted(int(m) for m in menu if m <= len(design))
        self.design = np.asarray(design)
        self.A_full = S.design_rows(cand_masks[self.design])
        self.parts = {}
        for m in self.menu:
            if m == 0:
                self.parts[0] = None
                continue
            A = self.A_full[:m]
            L = 1.0 / np.sqrt(np.maximum(s2[self.design[:m]], 1e-300))
            M = (L[:, None] * A) @ S1 @ (A.T * L[None, :])
            mu, U = np.linalg.eigh((M + M.T) / 2)
            mu = np.maximum(mu, 0.0)
            C = S1 @ (A.T * L[None, :]) @ U
            self.parts[m] = (mu, U, C, (C ** 2).sum(0), L)

    def trace_post(self, m: int, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, float)
        base = s * self.trS1
        if m == 0:
            return base
        mu, _, _, c, _ = self.parts[m]
        return base - ((s[:, None] ** 2) * c[None] / (s[:, None] * mu[None] + 1.0)).sum(1)

    def choose(self, s: np.ndarray, kappa: float) -> np.ndarray:
        obj = np.stack([self.trace_post(m, s) + kappa * m for m in self.menu], 1)
        return np.array(self.menu)[obj.argmin(1)]

    def serve(self, m0: np.ndarray, Wcand_design: np.ndarray, delta: np.ndarray, s: np.ndarray,
              m: np.ndarray) -> np.ndarray:
        """m0 (n, D) prior means; Wcand_design (n, M) probe values on the nested design; s, m per alert."""
        m1 = m0 + (delta - m0.sum(1))[:, None] * self.u_over_q[None, :]
        out = m1.copy()
        for mm in np.unique(m):
            if mm == 0:
                continue
            idx = np.where(m == mm)[0]
            mu, U, C, _, L = self.parts[int(mm)]
            A = self.A_full[:mm]
            r = Wcand_design[idx, :mm] - m1[idx] @ A.T                 # (k, m)
            w = s[idx, None] / (s[idx, None] * mu[None] + 1.0)        # (k, m)
            out[idx] = m1[idx] + ((r * L[None]) @ U * w) @ C.T
        return out


def calibrate_kappa(states_s: list[tuple[PACEState, np.ndarray]], budget: float, iters: int = 80) -> float:
    """Largest-spend kappa whose mean probes per alert over all (state, s) groups is <= budget."""
    n = sum(len(s) for _, s in states_s)
    if n == 0:
        return float("inf")

    def mean_m(kappa):
        return sum(st.choose(s, kappa).sum() for st, s in states_s) / n

    scale = max(max(st.trS1 for st, _ in states_s), 1e-300)
    lo, hi = -30.0, 30.0                                          # log10(kappa / scale)
    if mean_m(scale * 10 ** lo) <= budget:
        return scale * 10 ** lo
    for _ in range(iters):
        mid = (lo + hi) / 2
        if mean_m(scale * 10 ** mid) > budget:
            lo = mid
        else:
            hi = mid
    return scale * 10 ** hi


def pace_methods(st: PACEState, m0: np.ndarray, W_design: np.ndarray, delta: np.ndarray, s: np.ndarray,
                 budgets: list[float], rng: np.random.Generator, prefix: str = "pace") -> tuple[dict, dict]:
    """Adaptive PACE at each budget, plus the matched random-allocation and uniform controls."""
    res, rec = {}, {}
    for b in budgets:
        tag = f"b{b:g}".replace(".", "p")
        kappa = calibrate_kappa([(st, s)], b)
        m = st.choose(s, kappa)
        res[f"{prefix}_{tag}"] = st.serve(m0, W_design, delta, s, m)
        m_rand = rng.permutation(m)
        res[f"{prefix}_rand_{tag}"] = st.serve(m0, W_design, delta, s, m_rand)
        res[f"{prefix}_s1_{tag}"] = st.serve(m0, W_design, delta, np.ones_like(s), m)   # allocation only
        if b in st.menu:
            res[f"{prefix}_unif_{tag}"] = st.serve(m0, W_design, delta, s, np.full(len(s), int(b)))
        rec[tag] = {"m": m.tolist(), "mean_m": float(m.mean()), "kappa": float(kappa)}
    rec["s"] = s.tolist()
    return res, rec
