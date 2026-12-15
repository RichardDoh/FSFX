"""Amendment A6: anytime SCPC, a reference-free fidelity certificate, and certificate-driven switching.

Notation. v_x(S) is the interventional game of alert x, Delta = v(D) - v(empty), z_S = v(S) - v(empty),
mu is the Shapley-kernel distribution on coalitions of size 1..D-1, and phi* the Shapley values.

(1) Regression loss of an explanation (Lundberg & Lee 2017; the FastSHAP objective, Jethani et al. 2022):
        L(f) = E_{S~mu} (z_S - 1_S' f)^2 ,   phi* = argmin_{1'f = Delta} L(f)   (Charnes et al. 1988).
(2) Excess-loss identity. For f with 1'f = Delta,  L(f) - L(phi*) = a ||f - phi*||^2,
    a = P(i in S) - P(i, j in S) under mu. (The matrix E[1_S 1_S'] is a I + b 11'; the same structure
    is Lemma 3.3 of Musco & Witter, ICLR 2025, used there to analyse Leverage SHAP.)
    For any f, with f~ = f + (Delta - 1'f)/D 1:  ||f - phi*||^2 = (L(f~) - L(phi*))/a + (Delta - 1'f)^2/D.
(3) Certificate (reference-free): ||f - phi*||^2 <= U(f) = L(f~)/a + (Delta - 1'f)^2/D, and
    cos(f, phi*) >= sqrt(1 - U(f)/||f||^2) when U(f) < ||f||^2. L is estimated on coalitions drawn
    independently of f; an upper confidence bound replaces L by L_hat + z * se.
(4) Paired comparison (reference-free, unbiased): ||f - phi*||^2 - ||g - phi*||^2
        = (L(f~) - L(g~))/a + [(Delta - 1'f)^2 - (Delta - 1'g)^2]/D.
(6) Paired version (used by default). With w_S = v(S) - v(S^c) and a_S = 1_S - 1_{S^c},
        L_p(f) = E_{S~mu} (w_S - a_S' f)^2 ,  phi* = argmin_{1'f = Delta} L_p(f),
        L_p(f) - L_p(phi*) = 4a ||f - phi*||^2   for 1'f = Delta.
    Proof: complement symmetry of mu makes the gradient at phi* a multiple of 1; a_S'v = 2 1_S'v for 1'v = 0.
    L_p(phi*) = E[eta_S^2] is the mean squared paired-probe noise; it is zero for games whose interactions have
    order <= 2 (paired-probe lemma), so the certificate is then exact up to Monte Carlo error.
(5) Anytime SCPC: the SCPC posterior N(phi_scpc, Sigma_post) (on the efficiency hyperplane) is updated with
    n further paired probes w_S = a_S' phi + eta_S, S ~ mu, eta_S ~ N(0, s2). n = 0 gives SCPC; as n -> infinity
    the estimate converges to phi* (the data term is n times a sample average of L_p, minimised by phi*).
"""
from __future__ import annotations

import numpy as np

from .shapley import shapley_kernel_masks


def kernel_constant(D: int) -> float:
    """a = P(i in S) - P(i,j in S) for S ~ mu (Shapley kernel on sizes 1..D-1)."""
    s = np.arange(1, D)
    p = (D - 1) / (s * (D - s)); p = p / p.sum()
    p1 = float((p * s / D).sum())
    p2 = float((p * s * (s - 1) / (D * (D - 1))).sum())
    return p1 - p2


def hyperplane_basis(D: int) -> np.ndarray:
    """Orthonormal basis (D, D-1) of {x : 1'x = 0}."""
    Q, _ = np.linalg.qr(np.eye(D)[:, :-1] - 1.0 / D)
    return Q[:, :D - 1]


def eff_fix(F: np.ndarray, delta: np.ndarray) -> np.ndarray:
    D = F.shape[1]
    return F + ((delta - F.sum(1)) / D)[:, None]


# ------------------------------------------------------------------ certificate
def certificate(F: np.ndarray, delta: np.ndarray, Zc: np.ndarray, zc: np.ndarray, paired: bool = True,
                z_ucb: float = 2.326) -> dict:
    """Reference-free fidelity certificate for explanations F (n, D) of n alerts.
    Zc: (k, D) boolean certification coalitions (independent of F), zc: (n, k) values z_S = v(S) - v(empty).
    Returns per-alert arrays: L_hat, se, U (certified squared-l2 error bound, UCB), ccb (certified cosine
    lower bound, -1 where uncertified), e2_point (point estimate of the bound)."""
    n, D = F.shape
    a = kernel_constant(D)
    Ft = eff_fix(F, delta)
    R = zc - Ft @ Zc.T.astype(float)                       # residuals (n, k)
    sq = R ** 2
    if paired and Zc.shape[0] % 2 == 0:                     # pairs (S, S^c) are the independent units
        u = 0.5 * (sq[:, 0::2] + sq[:, 1::2])
    else:
        u = sq
    L_hat = u.mean(1)
    se = u.std(1, ddof=1) / np.sqrt(u.shape[1])
    eff_term = (delta - F.sum(1)) ** 2 / D
    U = (L_hat + z_ucb * se) / a + eff_term
    nf2 = (F ** 2).sum(1)
    ccb = np.where(U < nf2, np.sqrt(np.clip(1 - U / np.maximum(nf2, 1e-300), 0, 1)), -1.0)
    return {"L_hat": L_hat, "se": se, "U": U, "ccb": ccb, "e2_point": L_hat / a + eff_term, "a": a}


def certificate_paired(F: np.ndarray, delta: np.ndarray, Sc: np.ndarray, wc: np.ndarray, z_ucb: float = 2.326) -> dict:
    """Paired certificate (default). Sc: (k, D) boolean coalitions S ~ mu drawn independently of F (one per pair),
    wc: (n, k) paired values w_S = v(S) - v(S^c). Cost: 2k coalition evaluations per alert."""
    n, D = F.shape
    a = kernel_constant(D)
    A = np.where(Sc, 1.0, -1.0)
    u = (wc - eff_fix(F, delta) @ A.T) ** 2
    L_hat = u.mean(1)
    se = u.std(1, ddof=1) / np.sqrt(u.shape[1])
    eff_term = (delta - F.sum(1)) ** 2 / D
    U = (L_hat + z_ucb * se) / (4 * a) + eff_term
    nf2 = (F ** 2).sum(1)
    ccb = np.where(U < nf2, np.sqrt(np.clip(1 - U / np.maximum(nf2, 1e-300), 0, 1)), -1.0)
    return {"L_hat": L_hat, "se": se, "U": U, "ccb": ccb, "e2_point": L_hat / (4 * a) + eff_term, "a": a}


def paired_gap_p(Ff: np.ndarray, Fg: np.ndarray, delta: np.ndarray, Sc: np.ndarray, wc: np.ndarray) -> np.ndarray:
    """Reference-free unbiased estimate of ||f - phi*||^2 - ||g - phi*||^2 from paired values."""
    D = Ff.shape[1]
    a = kernel_constant(D)
    A = np.where(Sc, 1.0, -1.0)
    Lf = ((wc - eff_fix(Ff, delta) @ A.T) ** 2).mean(1)
    Lg = ((wc - eff_fix(Fg, delta) @ A.T) ** 2).mean(1)
    return (Lf - Lg) / (4 * a) + ((delta - Ff.sum(1)) ** 2 - (delta - Fg.sum(1)) ** 2) / D


def paired_gap(Ff: np.ndarray, Fg: np.ndarray, delta: np.ndarray, Zc: np.ndarray, zc: np.ndarray) -> np.ndarray:
    """Reference-free unbiased estimate of ||f - phi*||^2 - ||g - phi*||^2 per alert."""
    D = Ff.shape[1]
    a = kernel_constant(D)
    Zf = Zc.astype(float)
    Lf = ((zc - eff_fix(Ff, delta) @ Zf.T) ** 2).mean(1)
    Lg = ((zc - eff_fix(Fg, delta) @ Zf.T) ** 2).mean(1)
    return (Lf - Lg) / a + ((delta - Ff.sum(1)) ** 2 - (delta - Fg.sum(1)) ** 2) / D


# ------------------------------------------------------------------ estimators along a coalition sequence
def anytime_scpc(m_post: np.ndarray, Sig_post: np.ndarray, Z: np.ndarray, z: np.ndarray, s2: float,
                 budgets: list[int], paired: bool = True) -> dict:
    """Posterior means after the first n observations for every n in budgets (n = 0 returns m_post).
    m_post: (n_alerts, D) SCPC estimates (efficient); Sig_post: (D, D) SCPC posterior covariance (shared).
    paired=True: Z (N, D) are coalitions S, z (n_alerts, N) paired values w_S, rows a_S = 1_S - 1_{S^c}.
    paired=False: z are z_S = v(S) - v(empty), rows 1_S. Works in coordinates of the hyperplane."""
    D = m_post.shape[1]
    U = hyperplane_basis(D)
    P0 = U.T @ Sig_post @ U
    P0 = 0.5 * (P0 + P0.T) + 1e-12 * np.trace(P0) / (D - 1) * np.eye(D - 1)
    Prec0 = np.linalg.inv(P0)
    Arows = np.where(Z, 1.0, -1.0) if paired else Z.astype(float)
    ZU = Arows @ U                                         # (N, D-1)
    R0 = z - m_post @ Arows.T                              # innovations w.r.t. SCPC (n_alerts, N)
    out = {}
    for n in budgets:
        if n == 0:
            out[0] = m_post.copy(); continue
        A = ZU[:n]
        H = Prec0 + A.T @ A / s2
        theta = np.linalg.solve(H, (R0[:, :n] @ A).T / s2).T
        out[n] = m_post + theta @ U.T
    return out


def kernelshap_path(Z: np.ndarray, z: np.ndarray, delta: np.ndarray, budgets: list[int], paired: bool = True) -> dict:
    """Constrained least squares with exact efficiency on the first n observations (paired KernelSHAP when
    paired=True: rows a_S, values w_S; each observation costs two coalition evaluations)."""
    D = Z.shape[1]
    U = hyperplane_basis(D)
    base = (delta / D)[:, None] * np.ones((1, D))
    Arows = np.where(Z, 1.0, -1.0) if paired else Z.astype(float)
    R = z - base @ Arows.T
    ZU = Arows @ U
    out = {}
    for n in budgets:
        if n == 0:
            out[0] = base.copy(); continue
        theta = (np.linalg.pinv(ZU[:n], rcond=1e-10) @ R[:, :n].T).T
        out[n] = base + theta @ U.T
    return out


def residual_variance(Phi: np.ndarray, delta: np.ndarray, Z: np.ndarray, z: np.ndarray) -> float:
    """s2 = mean squared residual of the additive fit z_S ~ 1_S' phi at points with (reference) phi."""
    return float(((z - eff_fix(Phi, delta) @ Z.T.astype(float)) ** 2).mean())


# ------------------------------------------------------------------ certificate-driven switching
def adaptive(path_fn, Z: np.ndarray, z: np.ndarray, delta: np.ndarray, start_cost: int, schedule: list[int],
             target: float, z_ucb: float = 2.326) -> dict:
    """Certificate-driven stopping (paired observations; schedule counts pairs, cost counts coalition
    evaluations, 2 per pair). Batches of Z (sizes in schedule) are used test-then-train: batch k first
    certifies the current estimate (fitted on batches < k, hence independent of batch k), then is absorbed.
    Stop at the first certified cosine >= target, or when the schedule is exhausted (then the final estimate is
    returned uncertified). path_fn(n) -> estimates (n_alerts, D) after the first n coalitions.
    Returns per-alert estimate, coalitions used, certified flag and certified cosine bound."""
    n_al, D = z.shape[0], Z.shape[1]
    est = np.full((n_al, D), np.nan); cost = np.zeros(n_al); cert = np.zeros(n_al, bool); ccb = np.full(n_al, -1.0)
    active = np.ones(n_al, bool)
    used = 0
    for b in schedule:
        cur = path_fn(used)
        sl = slice(used, used + b)
        c = certificate_paired(cur, delta, Z[sl], z[:, sl], z_ucb=z_ucb)
        ok = active & (c["ccb"] >= target)
        est[ok], cost[ok], cert[ok], ccb[ok] = cur[ok], start_cost + 2 * (used + b), True, c["ccb"][ok]
        active &= ~ok
        used += b
        if not active.any():
            break
    if active.any():
        fin = path_fn(used)
        est[active], cost[active] = fin[active], start_cost + 2 * used
    return {"est": est, "cost": cost, "certified": cert, "ccb": ccb}


def draw_masks(D: int, k: int, rng: np.random.Generator, paired: bool = True) -> np.ndarray:
    """k coalitions from mu; paired=True appends complements (for the unpaired certificate)."""
    return shapley_kernel_masks(D, k, rng, paired=paired)


def draw_heads(D: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """k coalitions S ~ mu, one per pair (the complement is implied); for paired observations."""
    return shapley_kernel_masks(D, k, rng, paired=False)


# ------------------------------------------------------------------ one episode of amendment A6
def run_a6(ev, Xq, tq, dq, Pq, methods: dict, m_post, Sig_post, s2, start_cost: int, cfg: dict, rng) -> tuple[dict, dict]:
    """Everything A6 measures for one episode. ev: GameEvaluator (reference background), Xq/tq/dq/Pq: query
    alerts, their predicted class, efficiency totals and reference Shapley values; methods: name -> (n, D)
    explanations to certify; m_post/Sig_post/s2: SCPC posterior at the locked budget and probe-noise variance.
    Returns (new estimator outputs to score, per-episode A6 record)."""
    import time
    D = Xq.shape[1]
    n_fit, n_cert = int(cfg["fit_pairs"]), int(cfg["cert_pairs"])
    z_ucb = float(cfg["z_ucb"])
    S_fit = draw_heads(D, n_fit, rng)
    S_cert = draw_heads(D, n_cert, rng)            # independent of every estimate that is certified
    V = ev.values(Xq, tq, np.vstack([S_fit, ~S_fit, S_cert, ~S_cert]))
    w_fit = V[:, :n_fit] - V[:, n_fit:2 * n_fit]
    o = 2 * n_fit
    w_cert = V[:, o:o + n_cert] - V[:, o + n_cert:]
    out, rec = {}, {"D": D, "start_cost_scpc": start_cost, "z_ucb": z_ucb}
    any_b = [int(b) for b in cfg["anytime_pairs"]]
    ks_b = [b + (start_cost - 2) // 2 for b in any_b if b + (start_cost - 2) // 2 <= n_fit]
    t0 = time.perf_counter()
    any_path = anytime_scpc(m_post, Sig_post, S_fit, w_fit, s2, any_b)
    rec["anytime_ms_per_alert_all_budgets"] = 1e3 * (time.perf_counter() - t0) / len(Xq)
    ks_path = kernelshap_path(S_fit, w_fit, dq, ks_b)
    for b in any_b:
        out[f"a6_any_p{b}"] = any_path[b]
    for b in ks_b:
        out[f"a6_ksp_p{b}"] = ks_path[b]
    rec["cost"] = {**{f"a6_any_p{b}": start_cost + 2 * b for b in any_b},
                   **{f"a6_ksp_p{b}": 2 + 2 * b for b in ks_b}}
    # certificates of every method (incl. the reference itself, as a check of the reference)
    cert = {}
    allm = {**methods, **out, "reference": Pq}
    e2_true_ref = None
    for name, F in allm.items():
        if F is None or not np.all(np.isfinite(F)):
            continue
        c = certificate_paired(F, dq, S_cert, w_cert, z_ucb=z_ucb)
        e2 = ((F - Pq) ** 2).sum(1)
        cs = (F * Pq).sum(1) / np.maximum(np.linalg.norm(F, axis=1) * np.linalg.norm(Pq, axis=1), 1e-300)
        cert[name] = {"U": c["U"].tolist(), "e2_point": c["e2_point"].tolist(), "ccb": c["ccb"].tolist(),
                      "e2_true": e2.tolist(), "cos_true": cs.tolist()}
    # unpaired certificate (ablation) for the methods certified above, on the same coalitions
    v0 = ev.values(Xq, tq, np.zeros((1, D), bool))[:, 0]
    Zc = np.empty((2 * n_cert, D), bool); Zc[0::2], Zc[1::2] = S_cert, ~S_cert
    zc = np.empty((len(Xq), 2 * n_cert))
    zc[:, 0::2], zc[:, 1::2] = V[:, o:o + n_cert] - v0[:, None], V[:, o + n_cert:] - v0[:, None]
    for name in methods:
        F = methods[name]
        if F is None or not np.all(np.isfinite(F)):
            continue
        c = certificate(F, dq, Zc, zc, paired=True, z_ucb=z_ucb)
        cert[name]["U_unpaired"] = c["U"].tolist(); cert[name]["ccb_unpaired"] = c["ccb"].tolist()
    rec["cert"] = cert
    # reference-free paired comparisons (per alert) for the pre-registered pairs
    gaps = {}
    for a_, b_ in cfg["gap_pairs"]:
        if a_ in allm and b_ in allm:
            est = paired_gap_p(allm[a_], allm[b_], dq, S_cert, w_cert)
            tru = ((allm[a_] - Pq) ** 2).sum(1) - ((allm[b_] - Pq) ** 2).sum(1)
            gaps[f"{a_}__vs__{b_}"] = {"est": est.tolist(), "true": tru.tolist()}
    rec["gaps"] = gaps
    # certificate-driven switching: anytime SCPC vs paired KernelSHAP from scratch, same coalition stream
    sched = [int(x) for x in cfg["schedule_pairs"]]
    assert sum(sched) <= n_fit
    ad = {}
    for target in cfg["targets"]:
        for nm, fn, sc0 in [("anytime", lambda n: anytime_scpc(m_post, Sig_post, S_fit, w_fit, s2, [n])[n], start_cost),
                            ("ksp", lambda n: kernelshap_path(S_fit, w_fit, dq, [n])[n], 2)]:
            r = adaptive(fn, S_fit, w_fit, dq, sc0, sched, float(target), z_ucb=z_ucb)
            cs = (r["est"] * Pq).sum(1) / np.maximum(np.linalg.norm(r["est"], axis=1) * np.linalg.norm(Pq, axis=1), 1e-300)
            ad[f"{nm}_t{target}"] = {"cost": r["cost"].tolist(), "certified": r["certified"].astype(int).tolist(),
                                     "ccb": r["ccb"].tolist(), "cos_true": cs.tolist()}
    rec["adaptive"] = ad
    return out, rec
