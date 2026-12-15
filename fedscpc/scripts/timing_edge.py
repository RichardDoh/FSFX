"""Per-alert latency and one-off registration time on ONE CPU core with NumPy only (runs unchanged on a Raspberry Pi 4).

It uses the deployed architecture sizes (detector D-512-256-128-C, explainer (D+C)-128-128-D,
|B| = 12) with random weights: latency does not depend on the weight values.
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/timing_edge.py --D 61 --C 8 --out timing_server.json
"""
import argparse
import json
import os
import platform
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--D", type=int, default=61)
ap.add_argument("--C", type=int, default=8)
ap.add_argument("--nb", type=int, default=12)
ap.add_argument("--n_fit", type=int, default=50)
ap.add_argument("--reps", type=int, default=300)
ap.add_argument("--K", type=int, default=5, help="labelled windows of the new type (registration)")
ap.add_argument("--n_synth", type=int, default=40)
ap.add_argument("--m_train", type=int, default=16, help="permutations per registration target")
ap.add_argument("--n_cand", type=int, default=256)
ap.add_argument("--reg_reps", type=int, default=3)
ap.add_argument("--out", default="timing.json")
a = ap.parse_args()
rng = np.random.default_rng(0)
f32 = np.float32


def mlp(sizes):
    return [(rng.normal(0, (2 / i) ** .5, (i, o)).astype(f32), np.zeros(o, f32)) for i, o in zip(sizes[:-1], sizes[1:])]


def fwd(net, X, hidden=False):
    h = X
    for i, (W, b) in enumerate(net):
        prev = h
        h = h @ W + b
        if i < len(net) - 1:
            np.maximum(h, 0, out=h)
    return (h, prev) if hidden else h


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)


D, C, nb = a.D, a.C, a.nb
det, g = mlp([D, 512, 256, 128, C]), mlp([D + C, 128, 128, D])
B = rng.normal(size=(nb, D)).astype(f32)
x = rng.normal(size=(1, D)).astype(f32)
E = rng.normal(size=(a.n_fit, 128)).astype(f32); alpha = rng.normal(size=(a.n_fit, D)).astype(f32)
fB = softmax(fwd(det, B))


def bench(fn, reps):
    fn(); t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps * 1e3


def unadapted():
    p = softmax(fwd(det, x)); phi = fwd(g, np.hstack([x, p]))
    t = p.argmax(); return phi + (p[0, t] - fB[:, t].mean() - phi.sum()) / D


def fedlens_lite():
    logits, h = fwd(det, x, hidden=True); p = softmax(logits); t = p.argmax()
    phi = fwd(g, np.hstack([x, p])) + np.exp(-((h - E) ** 2).sum(1) / 2.0)[None] @ alpha
    return phi + (p[0, t] - fB[:, t].mean() - phi.sum()) / D


def make_scpc(m):
    S = rng.random((m, D)) < 0.5
    masks = np.vstack([S, ~S])
    A = np.where(S, 1.0, -1.0).astype(f32)
    G = rng.normal(size=(D, m)).astype(f32); uq = np.full(D, 1.0 / D, f32)

    def scpc():
        p = softmax(fwd(det, x)); t = p.argmax()
        m0 = fwd(g, np.hstack([x, p]))
        delta = p[0, t] - fB[:, t].mean()
        hyb = np.where(masks[:, None, :], x[None], B[None]).reshape(-1, D)
        v = softmax(fwd(det, hyb))[:, t].reshape(2 * m, nb).mean(1)
        y = v[:m] - v[m:]
        m1 = m0 + (delta - m0.sum()) * uq
        return m1 + (y - m1 @ A.T) @ G.T
    return scpc


def perm_shap(M=16):
    p = softmax(fwd(det, x)); t = p.argmax()
    rows = []
    for _ in range(M // 2):
        pi = rng.permutation(D)
        for perm in (pi, pi[::-1]):
            S = np.zeros(D, bool); rows.append(S.copy())
            for i in perm:
                S[i] = True; rows.append(S.copy())
    masks = np.array(rows)
    hyb = np.where(masks[:, None, :], x[None], B[None]).reshape(-1, D)
    return softmax(fwd(det, hyb))[:, t].mean()


def register(m=4):
    """One-off registration of a new type at the registering site (Algorithm, Sec. III-G):
    permutation-SHAP targets at P = support + synthetic neighbours, residual covariance, probe noise
    over the candidate pool, greedy A-optimal design and gain matrix. Returns stage times in seconds."""
    T = {}
    t0 = time.perf_counter()
    Xs = rng.normal(size=(a.K, D)).astype(f32)
    P = np.vstack([Xs, Xs[rng.integers(0, a.K, a.n_synth)] + 0.3 * rng.normal(size=(a.n_synth, D)).astype(f32)])
    t1 = time.perf_counter(); T["synthesise_s"] = t1 - t0
    phis = []
    for p_ in P:
        pr = softmax(fwd(det, p_[None])); t = pr.argmax()
        phi = np.zeros(D)
        for _ in range(a.m_train // 2):
            pi = rng.permutation(D)
            for perm in (pi, pi[::-1]):
                S = np.zeros(D, bool); rows = [S.copy()]
                for i in perm:
                    S[i] = True; rows.append(S.copy())
                hyb = np.where(np.array(rows)[:, None, :], p_[None, None], B[None]).reshape(-1, D)
                v = softmax(fwd(det, hyb))[:, t].reshape(D + 1, nb).mean(1)
                phi[perm] += np.diff(v)
        phis.append(phi / a.m_train)
    Phi = np.array(phis)
    t2 = time.perf_counter(); T["reference_targets_s"] = t2 - t1
    Pp = softmax(fwd(det, P)); G0 = fwd(g, np.hstack([P, Pp]))
    R = Phi - G0
    Sig = 0.8 * (R.T @ R) / len(P) + 0.2 * np.eye(D) + 1e-6 * np.eye(D)
    t3 = time.perf_counter(); T["covariance_s"] = t3 - t2
    cand = rng.random((a.n_cand, D)) < 0.5
    A = np.where(cand, 1.0, -1.0)
    masks = np.vstack([cand, ~cand])
    W = np.empty((len(P), a.n_cand))
    for j, p_ in enumerate(P):
        t = Pp[j].argmax()
        hyb = np.where(masks[:, None, :], p_[None, None], B[None]).reshape(-1, D)
        v = softmax(fwd(det, hyb))[:, t].reshape(2 * a.n_cand, nb).mean(1)
        W[j] = v[:a.n_cand] - v[a.n_cand:]
    s2 = ((W - Phi @ A.T) ** 2).mean(0) + 1e-12
    t4 = time.perf_counter(); T["probe_noise_s"] = t4 - t3
    one = np.ones(D); u = Sig @ one; Sig1 = Sig - np.outer(u, u) / (one @ u)
    chosen, C_ = [], Sig1.copy()
    for _ in range(m):
        Ac = A @ C_
        gain = (Ac ** 2).sum(1) / (np.einsum("ij,ij->i", Ac, A) + s2)
        gain[chosen] = -np.inf
        k = int(np.argmax(gain)); chosen.append(k)
        c = C_ @ A[k]; C_ = C_ - np.outer(c, c) / (A[k] @ c + s2[k])
    Am = A[chosen]
    Gm = Sig1 @ Am.T @ np.linalg.inv(Am @ Sig1 @ Am.T + np.diag(s2[chosen]))
    T["design_gain_s"] = time.perf_counter() - t4
    T["total_s"] = time.perf_counter() - t0
    T["detector_evaluations"] = int(len(P) * (a.m_train * (D + 1) * nb + 2 * a.n_cand * nb + 1))
    return T


res = {"machine": platform.machine(), "processor": platform.processor(), "platform": platform.platform(),
       "numpy": np.__version__, "D": D, "C": C, "nb": nb,
       "unadapted_ms": bench(unadapted, a.reps), "fedlens_lite_ms": bench(fedlens_lite, a.reps)}
for m in (2, 4, 8, 16):
    res[f"scpc_m{m}_ms"] = bench(make_scpc(m), max(20, a.reps // 4))
    res[f"scpc_m{m}_detector_evals"] = 1 + 2 * m * nb
res["permutation_shap_M16_ms"] = bench(perm_shap, 5)
reg = [register() for _ in range(a.reg_reps)]
res["registration"] = {k: float(np.median([r[k] for r in reg])) for k in reg[0]}
res["registration"]["settings"] = {"K": a.K, "n_synth": a.n_synth, "m_train": a.m_train, "n_cand": a.n_cand,
                                   "reps": a.reg_reps, "statistic": "median"}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
