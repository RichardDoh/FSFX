"""Shapley-Consistent Posterior Correction (SCPC).

Estimator (Definition 1 of the technical report):
    phi_hat(x) = argmin_{1'phi = Delta(x)} ||phi - m0(x)||^2_{Sigma^-1} + ||y(x) - A phi||^2_{N^-1}
where y(x) are paired probes w_S(x) = v_x(S) - v_x(S^c) and A has rows a_S = 1_S - 1_{S^c}.
Closed form: exact conditioning on efficiency, then Gaussian conditioning on the probes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def design_rows(S_masks: np.ndarray) -> np.ndarray:
    return np.where(S_masks, 1.0, -1.0)


def condition_efficiency(m0: np.ndarray, Sigma: np.ndarray, delta: np.ndarray):
    """Exact conditioning of N(m0, Sigma) on 1'phi = delta (a Sigma-oblique projection)."""
    u = Sigma.sum(1)
    q = u.sum()
    m1 = m0 + ((delta - m0.sum(1)) / q)[:, None] * u[None, :]
    return m1, Sigma - np.outer(u, u) / q, u, q


def posterior_cov(Sigma: np.ndarray, A: np.ndarray, s2: np.ndarray) -> np.ndarray:
    _, S1, _, _ = condition_efficiency(np.zeros((1, len(Sigma))), Sigma, np.zeros(1))
    if len(A) == 0:
        return S1
    G = S1 @ A.T @ np.linalg.pinv(A @ S1 @ A.T + np.diag(s2), rcond=1e-12, hermitian=True)
    return S1 - G @ A @ S1


@dataclass
class SCPCState:
    """Everything a gateway needs to serve type tau: O(D m) numbers (+ the prior mean's own state)."""
    u_over_q: np.ndarray          # (D,)  Sigma 1 / (1' Sigma 1)
    A: np.ndarray                 # (m, D) design rows
    S_masks: np.ndarray           # (m, D) probe coalitions
    G: np.ndarray                 # (D, m) gain
    Sigma: np.ndarray             # kept for analysis / pooling, not needed at serving

    @classmethod
    def build(cls, Sigma: np.ndarray, S_masks: np.ndarray, s2: np.ndarray) -> "SCPCState":
        A = design_rows(S_masks) if len(S_masks) else np.zeros((0, len(Sigma)))
        _, S1, u, q = condition_efficiency(np.zeros((1, len(Sigma))), Sigma, np.zeros(1))
        if len(A):
            G = S1 @ A.T @ np.linalg.pinv(A @ S1 @ A.T + np.diag(s2), rcond=1e-12, hermitian=True)
        else:
            G = np.zeros((len(Sigma), 0))
        return cls(u / q, A, S_masks, G, Sigma)

    def serve(self, m0: np.ndarray, y: np.ndarray, delta: np.ndarray) -> np.ndarray:
        m1 = m0 + (delta - m0.sum(1))[:, None] * self.u_over_q[None, :]
        if self.A.shape[0] == 0:
            return m1
        return m1 + (y - m1 @ self.A.T) @ self.G.T

    def serving_bytes(self, dtype_bytes: int = 4) -> int:
        return (self.u_over_q.size + self.G.size) * dtype_bytes + int(np.ceil(self.A.size / 8))


def shrink_cov(S_emp: np.ndarray, S_prior: np.ndarray, n: float, n0: float, ridge: float) -> np.ndarray:
    """Shrinkage towards a scale-matched prior (Ledoit-Wolf style); keeps the condition number bounded."""
    D = len(S_emp)
    Sp = S_prior * (np.trace(S_emp) / max(np.trace(S_prior), 1e-300))
    S = (n * S_emp + n0 * Sp) / (n + n0)
    return S + ridge * max(np.trace(S), 1e-300) / D * np.eye(D)


def probe_noise(Wp: np.ndarray, Phi: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Per-probe mean squared interaction noise eta = w - A phi on points with known phi."""
    return ((Wp - Phi @ A.T) ** 2).mean(0)


def greedy_aopt(Sigma: np.ndarray, cand_masks: np.ndarray, cand_s2: np.ndarray, m: int) -> np.ndarray:
    """Greedy A-optimal design: minimise trace of the posterior covariance (no approximation guarantee).
    Rank-one updates keep each step O(|C| D^2)."""
    A_c = design_rows(cand_masks)
    _, P, _, _ = condition_efficiency(np.zeros((1, len(Sigma))), Sigma, np.zeros(1))
    chosen: list[int] = []
    for _ in range(min(m, len(cand_masks))):
        PA = A_c @ P                                       # (C, D)
        denom = (PA * A_c).sum(1) + cand_s2                # a' P a + s2
        gain = (PA ** 2).sum(1) / denom                    # trace reduction ||P a||^2 / (a'Pa + s2)
        gain[chosen] = -np.inf
        j = int(np.argmax(gain))
        chosen.append(j)
        Pa = PA[j]
        P = P - np.outer(Pa, Pa) / denom[j]
    return np.array(chosen, dtype=int)


def constrained_ls(A: np.ndarray, y: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Minimum-norm (around delta/D) solution of A phi ~ y subject to 1'phi = delta (paired KernelSHAP)."""
    D = A.shape[1]
    base = (delta / D)[:, None] * np.ones((1, D))
    P = np.eye(D) - np.ones((D, D)) / D
    sol = (y - base @ A.T) @ np.linalg.pinv(A @ P, rcond=1e-10).T
    return base + sol @ P.T


def effective_rank(S: np.ndarray) -> float:
    ev = np.clip(np.linalg.eigvalsh(S), 0, None)
    return float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-300))
