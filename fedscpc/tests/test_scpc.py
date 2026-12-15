"""SCPC estimator: closed form, limits, guarantees (Theorems 3-4), design."""
import itertools
import math

import numpy as np

from fedscpc import scpc as S
from fedscpc.explainers import eff_project


def rand_spd(D, rng):
    L = rng.normal(size=(D, D))
    return L @ L.T + 0.1 * np.eye(D)


def harsanyi_game(D, order, rng):
    coef = {T: rng.normal() for k in range(1, order + 1) for T in itertools.combinations(range(D), k)}
    v = np.zeros(1 << D)
    for s in range(1 << D):
        mem = {i for i in range(D) if s >> i & 1}
        v[s] = sum(c for T, c in coef.items() if set(T) <= mem)
    return v


def shapley_table(v, D):
    f = math.factorial
    phi = np.zeros(D)
    for i in range(D):
        for s in range(1 << D):
            if not s >> i & 1:
                k = bin(s).count("1")
                phi[i] += f(k) * f(D - k - 1) / f(D) * (v[s | 1 << i] - v[s])
    return phi


def probes(v, D, masks):
    full = (1 << D) - 1
    idx = np.array([int((m.astype(int) << np.arange(D)).sum()) for m in masks])
    return v[idx] - v[full - idx]


def serve(m0, Sig, masks, y, s2, delta):
    return S.SCPCState.build(Sig, masks, s2).serve(m0, y, delta)


def test_closed_form_equals_kkt():
    rng = np.random.default_rng(0)
    D, m = 9, 4
    Sig = rand_spd(D, rng)
    masks = rng.random((m, D)) < 0.5
    A = S.design_rows(masks)
    m0, y, s2, delta = rng.normal(size=(1, D)), rng.normal(size=(1, m)), rng.uniform(.01, .1, m), rng.normal(size=1)
    post = serve(m0, Sig, masks, y, s2, delta)[0]
    Si, Ni = np.linalg.inv(Sig), np.diag(1 / s2)
    KKT = np.block([[Si + A.T @ Ni @ A, np.ones((D, 1))], [np.ones((1, D)), np.zeros((1, 1))]])
    sol = np.linalg.solve(KKT, np.concatenate([Si @ m0[0] + A.T @ Ni @ y[0], delta]))[:D]
    assert np.allclose(post, sol, atol=1e-8)
    assert abs(post.sum() - delta[0]) < 1e-10


def test_limits():
    rng = np.random.default_rng(1)
    D = 8
    Sig = rand_spd(D, rng)
    delta = rng.normal(size=1)
    m0 = eff_project(rng.normal(size=(1, D)), delta)
    # zero probes -> prior mean (FedLENS-lite special case)
    assert np.allclose(serve(m0, Sig, np.zeros((0, D), bool), np.zeros((1, 0)), np.zeros(0), delta), m0)
    # Sigma -> 0 -> prior mean
    masks = rng.random((3, D)) < 0.5
    y = rng.normal(size=(1, 3))
    assert np.allclose(serve(m0, 1e-12 * Sig, masks, y, np.ones(3), delta), m0, atol=1e-6)
    # flat prior, many probes, tiny noise -> constrained least squares
    masks = rng.random((30, D)) < 0.5
    y = rng.normal(size=(1, 30))
    flat = serve(m0, 1e8 * np.eye(D), masks, y, 1e-6 * np.ones(30), delta)
    assert np.allclose(flat, S.constrained_ls(S.design_rows(masks), y, delta), atol=1e-5)


def test_theorem3_nonexpansion_order2():
    rng = np.random.default_rng(2)
    D = 7
    for _ in range(60):
        v = harsanyi_game(D, 2, rng)
        phi = shapley_table(v, D); delta = np.array([v[-1] - v[0]])
        masks = rng.random((rng.integers(1, D), D)) < 0.5
        masks = masks[(masks.sum(1) > 0) & (masks.sum(1) < D)]
        if len(masks) == 0:
            continue
        Sig = rand_spd(D, rng)
        m0 = eff_project((phi + rng.normal(scale=2, size=D))[None], delta)
        post = serve(m0, Sig, masks, probes(v, D, masks)[None], 1e-13 * np.ones(len(masks)), delta)[0]
        Si = np.linalg.inv(Sig)
        nrm = lambda z: math.sqrt(z @ Si @ z)
        assert nrm(post - phi) <= nrm(m0[0] - phi) * (1 + 1e-6)


def test_theorem4_noisy_bound_order3():
    rng = np.random.default_rng(3)
    D = 7
    for _ in range(60):
        v = harsanyi_game(D, 3, rng)
        phi = shapley_table(v, D); delta = np.array([v[-1] - v[0]])
        masks = rng.random((rng.integers(1, 2 * D), D)) < 0.5
        masks = masks[(masks.sum(1) > 0) & (masks.sum(1) < D)]
        if len(masks) == 0:
            continue
        y = probes(v, D, masks)
        eta = y - S.design_rows(masks) @ phi
        s2 = rng.uniform(0.05, 2, len(masks))
        Sig = rand_spd(D, rng)
        m0 = eff_project((phi + rng.normal(size=D))[None], delta)
        post = serve(m0, Sig, masks, y[None], s2, delta)[0]
        Si = np.linalg.inv(Sig)
        nrm = lambda z: math.sqrt(z @ Si @ z)
        assert nrm(post - phi) <= nrm(m0[0] - phi) + 0.5 * np.linalg.norm(eta / np.sqrt(s2)) + 1e-9


def test_greedy_aopt_first_pick_and_monotone():
    rng = np.random.default_rng(4)
    D = 10
    Sig = rand_spd(D, rng)
    cand = rng.random((40, D)) < 0.5
    s2 = rng.uniform(0.1, 1, 40)
    des = S.greedy_aopt(Sig, cand, s2, 5)
    trs = [np.trace(S.posterior_cov(Sig, S.design_rows(cand[[j]]), s2[[j]])) for j in range(40)]
    assert des[0] == int(np.argmin(trs))
    t_prev = np.inf
    for k in range(1, 6):
        t = np.trace(S.posterior_cov(Sig, S.design_rows(cand[des[:k]]), s2[des[:k]]))
        assert t <= t_prev + 1e-12
        t_prev = t
    assert len(set(des)) == 5
