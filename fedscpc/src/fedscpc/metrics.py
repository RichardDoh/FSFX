"""Explanation-quality metrics and detector diagnostics."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr

from .corrections import sqdist
from .shapley import GameEvaluator

_trapz = getattr(np, "trapezoid", None) or np.trapz


def cosine(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A * B).sum(1) / np.maximum(np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1), 1e-12)


def topk_overlap(A: np.ndarray, B: np.ndarray, k: int = 5) -> np.ndarray:
    ta = np.argsort(-np.abs(A), 1)[:, :k]
    tb = np.argsort(-np.abs(B), 1)[:, :k]
    return np.array([len(set(a) & set(b)) / k for a, b in zip(ta, tb)])


def spearman_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    ra = np.apply_along_axis(rankdata, 1, A)
    rb = np.apply_along_axis(rankdata, 1, B)
    return cosine(ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True))


def rel_l2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.linalg.norm(A - B, axis=1) / np.maximum(np.linalg.norm(B, axis=1), 1e-12)


def quality(Phi: np.ndarray, Ref: np.ndarray) -> dict:
    return {"cos": float(cosine(Phi, Ref).mean()), "top5": float(topk_overlap(Phi, Ref).mean()),
            "spearman": float(np.nanmean(spearman_rows(Phi, Ref))), "rel_l2": float(rel_l2(Phi, Ref).mean())}


def deletion_insertion(ev: GameEvaluator, X: np.ndarray, t: np.ndarray, Phi: np.ndarray, steps: int = 11) -> dict:
    """(FedLENS v6) Features replaced by background values in the explanation's order (deletion) or
    restored into the background (insertion); area under the predicted-class probability curve."""
    n, D = X.shape
    fr = np.linspace(0, 1, steps)
    ks = np.round(fr * D).astype(int)
    order = np.argsort(-Phi, 1)
    masks_del = np.zeros((n, steps, D), bool)
    masks_ins = np.zeros((n, steps, D), bool)
    for i in range(n):
        for s, k in enumerate(ks):
            top = order[i, :k]
            m = np.ones(D, bool); m[top] = False
            masks_del[i, s] = m
            masks_ins[i, s] = ~m
    Vd = ev.values(X, t, masks_del)
    Vi = ev.values(X, t, masks_ins)
    return {"deletion": float(_trapz(Vd, fr, axis=1).mean()),
            "insertion": float(_trapz(Vi, fr, axis=1).mean())}


def nc1(H: np.ndarray, y: np.ndarray) -> float:
    """Neural-collapse NC1 = tr(S_W S_B^+)/C (Papyan et al., 2020); lower = more collapsed."""
    mu = H.mean(0)
    cls = np.unique(y)
    Sw = np.zeros((H.shape[1],) * 2); Sb = np.zeros_like(Sw)
    for c in cls:
        Hc = H[y == c]; mc = Hc.mean(0)
        Sw += (Hc - mc).T @ (Hc - mc) / len(H)
        Sb += np.outer(mc - mu, mc - mu) / len(cls)
    return float(np.trace(Sw @ np.linalg.pinv(Sb)) / len(cls))


def distance_alignment(E: np.ndarray, Phi: np.ndarray) -> float:
    """Spearman correlation between pairwise distances in a representation and in Shapley space."""
    if len(E) < 4:
        return float("nan")
    iu = np.triu_indices(len(E), 1)
    return float(spearmanr(np.sqrt(sqdist(E, E))[iu], np.sqrt(sqdist(Phi, Phi))[iu])[0])


def auroc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    if len(scores_pos) == 0 or len(scores_neg) == 0:
        return float("nan")
    s = np.concatenate([scores_pos, scores_neg])
    r = rankdata(s)
    n1 = len(scores_pos)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(scores_neg)))
