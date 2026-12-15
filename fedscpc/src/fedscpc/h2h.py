"""Head-to-head baselines from the closest published work, at matched per-alert query budgets.

Budget = number of coalition-game evaluations per alert (each = |B| detector evaluations), counting the empty and
full coalitions. SCPC with m probes uses 2m + 2 (m = 4 -> 10, m = 8 -> 18).

  shapiq estimators (official implementations, shapiq >= 1.9):
    kernelshap   KernelSHAP with paired sampling (Lundberg & Lee 2017; Covert & Lee 2021)
    leverageshap Leverage SHAP (Musco & Witter, ICLR 2025)
    oddshap      OddSHAP (ICML 2026)
    shapleig     ShaplEIG, Bayesian experimental design (Rundel et al., ICML 2026); needs budget > D + 1
  cv_leverageshap   LeverageSHAP on the residual game v - u_g, where u_g is the additive game of the amortised
                    explainer g (control variate / regression adjustment in the sense of Witter et al., NeurIPS 2025,
                    with g as the surrogate): phi = g + SV(v - u_g). Unbiased in the sense of the estimator.
  selective_leverageshap  'explanation with initial guess' in the spirit of Selective Explanations
                    (Paes et al., NeurIPS 2024): lambda * g + (1 - lambda) * LeverageSHAP_b, lambda fitted per new type
                    on the support + synthetic points (where reference attributions are known). Re-implemented from the
                    paper's description, not the authors' code.
"""
from __future__ import annotations

import time
import warnings

import numpy as np

from .explainers import eff_project
from .shapley import GameEvaluator


def resolve_budget(b, D: int) -> int:
    if isinstance(b, str):
        b = b.replace(" ", "")
        if b.startswith("D+"):
            return D + int(b[2:])
        if b.startswith("2D+"):
            return 2 * D + int(b[3:])
        return int(b)
    return int(b)


class CachedGame:
    """Coalition game of one alert; v(empty) and v(full) are computed once and reused (counted once)."""

    def __init__(self, ev: GameEvaluator, x: np.ndarray, t: int, g_phi: np.ndarray | None = None):
        self.ev, self.x, self.t = ev, x[None, :], np.array([t])
        D = x.shape[0]
        V = ev.values(self.x, self.t, np.array([np.zeros(D, bool), np.ones(D, bool)]))[0]
        self.v0, self.vN = float(V[0]), float(V[1])
        self.g_phi = g_phi            # if set, the game is the residual v - u_g (control variate)
        self.n_calls = 2

    def __call__(self, C: np.ndarray) -> np.ndarray:
        C = np.asarray(C, dtype=bool)
        out = np.empty(len(C))
        empty, full = ~C.any(1), C.all(1)
        mid = ~(empty | full)
        out[empty], out[full] = self.v0, self.vN
        if mid.any():
            out[mid] = self.ev.values(self.x, self.t, C[mid])[0]
            self.n_calls += int(mid.sum())
        if self.g_phi is not None:
            out = out - self.v0 - C.astype(float) @ self.g_phi
        return out


def _approximator(name: str, D: int, seed: int):
    import shapiq.approximator as A
    if name == "kernelshap":
        return A.KernelSHAP(n=D, pairing_trick=True, random_state=seed)
    if name == "leverageshap":
        return A.LeverageSHAP(n=D, random_state=seed)
    if name == "oddshap":
        return A.OddSHAP(n=D, random_state=seed)
    if name == "shapleig":
        return A.ShaplEIG(n=D, random_state=seed, show_progress=False)
    raise ValueError(name)


def estimate(name: str, game, D: int, budget: int, seed: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iv = _approximator(name, D, seed).approximate(budget=budget, game=game)
    return np.array([iv[(i,)] for i in range(D)], dtype=float)


def query_baselines(ev: GameEvaluator, X: np.ndarray, t: np.ndarray, delta: np.ndarray, G: np.ndarray,
                    hcfg: dict, seed: int) -> tuple[dict, dict]:
    """K-independent baselines on the query alerts. Returns (attributions per method, ms per alert per method)."""
    n, D = X.shape
    res: dict = {}
    ms: dict = {}
    for name in set(hcfg.get("estimators", [])) | {"leverageshap"}:      # warm-up: exclude import/JIT time
        estimate(name, lambda C: np.asarray(C, float).sum(1), D, max(10, D + 2) if name == "shapleig" else 10, 0)
    if hcfg.get("shapleig_budgets"):
        estimate("shapleig", lambda C: np.asarray(C, float).sum(1), D, D + 2, 0)
    for name in hcfg.get("estimators", []):
        for b in hcfg.get("budgets", []):
            bb = resolve_budget(b, D)
            key = f"h2h_{name}_b{bb}"
            out, t0 = np.empty((n, D)), time.perf_counter()
            for i in range(n):
                out[i] = estimate(name, CachedGame(ev, X[i], t[i]), D, bb, seed + i)
            ms[key] = (time.perf_counter() - t0) / n * 1e3
            res[key] = eff_project(out, delta)
    for b in hcfg.get("shapleig_budgets", []):
        bb = resolve_budget(b, D)
        if bb <= D + 1:
            continue                                   # infeasible for ShaplEIG (initial design = D + 1)
        key = f"h2h_shapleig_b{bb}"
        out, t0 = np.empty((n, D)), time.perf_counter()
        for i in range(n):
            out[i] = estimate("shapleig", CachedGame(ev, X[i], t[i]), D, bb, seed + i)
        ms[key] = (time.perf_counter() - t0) / n * 1e3
        res[key] = eff_project(out, delta)
    for b in hcfg.get("cv_budgets", []):
        bb = resolve_budget(b, D)
        key = f"h2h_cv_leverageshap_b{bb}"
        out, t0 = np.empty((n, D)), time.perf_counter()
        for i in range(n):
            out[i] = G[i] + estimate("leverageshap", CachedGame(ev, X[i], t[i], g_phi=G[i]), D, bb, seed + i)
        ms[key] = (time.perf_counter() - t0) / n * 1e3
        res[key] = eff_project(out, delta)
    return res, ms


def selective_baseline(ev: GameEvaluator, Xp: np.ndarray, tp: np.ndarray, Pp: np.ndarray, Gp: np.ndarray,
                       q_lev: dict, Gq: np.ndarray, dq: np.ndarray, hcfg: dict, seed: int) -> dict:
    """lambda * g + (1 - lambda) * LeverageSHAP_b with lambda fitted on the type's fitted points."""
    out = {}
    D = Xp.shape[1]
    for b in hcfg.get("selective_budgets", []):
        bb = resolve_budget(b, D)
        key_q = f"h2h_leverageshap_b{bb}"
        if key_q not in q_lev:
            continue
        L = np.array([estimate("leverageshap", CachedGame(ev, Xp[i], tp[i]), D, bb, seed + i) for i in range(len(Xp))])
        u, w = (Gp - L).ravel(), (Pp - L).ravel()
        lam = float(np.clip(u @ w / max(u @ u, 1e-300), 0.0, 1.0))
        out[f"h2h_selective_leverageshap_b{bb}"] = lam * Gq + (1 - lam) * q_lev[key_q]
    return out
