"""Interventional coalition games and Shapley estimators (torch-batched; CPU or GPU).

v_x(S) = sum_b w_b f_t(x_S (+) b_{S^c}),  t = predicted class of x, background b with weights w_b.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from .models import Detector


class GameEvaluator:
    def __init__(self, det: Detector, B: np.ndarray, batch_rows: int = 400_000, weights: np.ndarray | None = None):
        self.det = det
        self.device = det.device
        self.B = torch.as_tensor(B, dtype=torch.float32, device=self.device)
        w = np.ones(len(B)) / len(B) if weights is None else np.asarray(weights, float) / np.sum(weights)
        self.w = torch.as_tensor(w, dtype=torch.float32, device=self.device)
        self.batch_rows = int(batch_rows)
        self.n_evals = 0                                     # detector evaluations performed (cost accounting)

    @torch.no_grad()
    def values(self, X: np.ndarray, t: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """masks: (k, D) shared or (n, k, D) per input. Returns V (n, k) in float64."""
        n, D = X.shape
        nb = self.B.shape[0]
        shared = masks.ndim == 2
        k = masks.shape[-2]
        V = np.empty((n, k))
        Xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        Mt = torch.as_tensor(masks, dtype=torch.bool, device=self.device)
        tt = torch.as_tensor(t, dtype=torch.long, device=self.device)
        k_chunk = max(1, min(k, self.batch_rows // nb))
        n_chunk = max(1, self.batch_rows // (k_chunk * nb))
        for i in range(0, n, n_chunk):
            xi = Xt[i:i + n_chunk]
            ti = tt[i:i + n_chunk]
            for j in range(0, k, k_chunk):
                mj = Mt[j:j + k_chunk] if shared else Mt[i:i + n_chunk, j:j + k_chunk]
                if shared:
                    mj = mj.unsqueeze(0).expand(len(xi), -1, -1)
                hyb = torch.where(mj[:, :, None, :], xi[:, None, None, :], self.B[None, None])
                P = self.det.proba_t(hyb.reshape(-1, D)).reshape(len(xi), mj.shape[1], nb, -1)
                pt = torch.gather(P, 3, ti[:, None, None, None].expand(-1, mj.shape[1], nb, 1))[..., 0]
                V[i:i + len(xi), j:j + mj.shape[1]] = (pt @ self.w).double().cpu().numpy()
                self.n_evals += len(xi) * mj.shape[1] * nb
        return V

    def efficiency_total(self, X: np.ndarray, t: np.ndarray) -> np.ndarray:
        D = X.shape[1]
        V = self.values(X, t, np.array([np.zeros(D, bool), np.ones(D, bool)]))
        return V[:, 1] - V[:, 0]


def predicted_class(det: Detector, X: np.ndarray) -> np.ndarray:
    return det.proba(X).argmax(1)


def permutation_shap(ev: GameEvaluator, X: np.ndarray, t: np.ndarray, M: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Antithetic permutation sampling (Strumbelj & Kononenko, 2014): M/2 permutations and their reverses.
    Satisfies efficiency exactly (telescoping). Cost: M (D+1) |B| detector evaluations per input."""
    n, D = X.shape
    half = max(1, M // 2)
    perms = np.stack([np.stack([rng.permutation(D) for _ in range(half)]) for _ in range(n)])
    perms = np.concatenate([perms, perms[:, :, ::-1]], axis=1)             # (n, M, D)
    rank = np.argsort(perms, axis=2)                                       # rank[f] = position of f
    out = np.empty((n, D))
    # process inputs in groups to bound the (n, M, D+1, D) mask tensor
    per_x_rows = perms.shape[1] * (D + 1) * len(ev.B)
    g = max(1, ev.batch_rows // per_x_rows)
    steps = np.arange(D + 1)
    for i in range(0, n, g):
        r = rank[i:i + g]
        masks = r[:, :, None, :] < steps[None, None, :, None]               # (g, M, D+1, D)
        V = ev.values(X[i:i + g], t[i:i + g], masks.reshape(len(r), -1, D)).reshape(len(r), -1, D + 1)
        dV = np.diff(V, axis=2)                                              # (g, M, D): marginal at position j
        out[i:i + g] = np.take_along_axis(dV, r, axis=2).mean(1)
    return out


def exact_shapley(ev: GameEvaluator, X: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Exact interventional Shapley values by enumeration (only for small D; used in tests)."""
    n, D = X.shape
    masks = ((np.arange(1 << D)[:, None] >> np.arange(D)[None]) & 1).astype(bool)
    V = ev.values(X, t, masks)
    fact = [math.factorial(k) for k in range(D + 1)]
    phi = np.zeros((n, D))
    sizes = masks.sum(1)
    for i in range(D):
        wo = np.where(~masks[:, i])[0]
        w = np.array([fact[s] * fact[D - s - 1] / fact[D] for s in sizes[wo]])
        phi[:, i] = (V[:, wo | (1 << i)] - V[:, wo]) @ w
    return phi


def shapley_kernel_masks(D: int, k: int, rng: np.random.Generator, paired: bool = True) -> np.ndarray:
    """Coalitions drawn from the Shapley kernel distribution mu (size ~ (D-1)/(s(D-s)), uniform within size).
    With paired=True, every coalition is followed by its complement (k rounded up to even)."""
    s = np.arange(1, D)
    p = (D - 1) / (s * (D - s)); p /= p.sum()
    n_draw = (k + 1) // 2 if paired else k
    out = []
    for _ in range(n_draw):
        S = np.zeros(D, bool)
        S[rng.choice(D, rng.choice(s, p=p), replace=False)] = True
        out.append(S)
        if paired:
            out.append(~S)
    return np.array(out[:k] if not paired else out)


def kernel_shap(ev: GameEvaluator, X: np.ndarray, t: np.ndarray, n_coalitions: int,
                rng: np.random.Generator) -> np.ndarray:
    """KernelSHAP as constrained least squares (Lundberg & Lee, 2017; Covert & Lee, 2021) with paired
    sampling from the Shapley kernel distribution and the exact efficiency constraint."""
    n, D = X.shape
    out = np.empty((n, D))
    for i in range(n):
        Z = shapley_kernel_masks(D, n_coalitions, rng)
        masks = np.vstack([np.zeros(D, bool), np.ones(D, bool), Z])
        V = ev.values(X[i:i + 1], t[i:i + 1], masks)[0]
        v0, vN, vs = V[0], V[1], V[2:]
        delta = vN - v0
        Zf = Z.astype(float)
        A = Zf[:, :-1] - Zf[:, -1:]
        b = vs - v0 - Zf[:, -1] * delta
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        out[i] = np.append(sol, delta - sol.sum())
    return out


def paired_probe_values(ev: GameEvaluator, X: np.ndarray, t: np.ndarray, S_masks: np.ndarray) -> np.ndarray:
    """w_S(x) = v_x(S) - v_x(S^c) for each probe S (shared across inputs). Returns (n, m)."""
    if len(S_masks) == 0:
        return np.zeros((len(X), 0))
    V = ev.values(X, t, np.vstack([S_masks, ~S_masks]))
    m = len(S_masks)
    return V[:, :m] - V[:, m:]


def all_masks(D: int) -> np.ndarray:
    return np.array(list(itertools.product([False, True], repeat=D)))
