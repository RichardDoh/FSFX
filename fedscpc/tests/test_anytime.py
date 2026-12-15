"""Exact checks of the A6 mathematics on small games enumerated exhaustively."""
import itertools
import numpy as np
from fedscpc.anytime import (anytime_scpc, certificate_paired, draw_heads, kernel_constant, kernelshap_path,
                             paired_gap_p)


def _game(D, rng, third=0.0):
    """Value function with pairwise (and optional third-order) interactions; exact Shapley via dividends."""
    w1 = rng.normal(size=D); W2 = np.triu(rng.normal(size=(D, D)), 1) * 0.5
    trip = [tuple(rng.choice(D, 3, replace=False)) for _ in range(3)]
    def v(S):
        s = S.astype(float)
        return s @ w1 + s @ W2 @ s + third * sum(s[i] * s[j] * s[k] for i, j, k in trip)
    phi = w1 + 0.5 * (W2 + W2.T).sum(1)
    for i, j, k in trip:
        phi[[i, j, k]] += third / 3
    return v, phi


def _exact_Lp(f, v, D):
    s = np.arange(1, D); p = (D - 1) / (s * (D - s)); p /= p.sum()
    tot = 0.0
    for k in range(1, D):
        sub = [np.isin(np.arange(D), c) for c in itertools.combinations(range(D), k)]
        for S in sub:
            a = np.where(S, 1.0, -1.0)
            tot += p[k - 1] / len(sub) * (v(S) - v(~S) - a @ f) ** 2
    return tot


def test_paired_identity_and_minimiser():
    rng = np.random.default_rng(0); D = 7
    v, phi = _game(D, rng, third=0.7)
    a = kernel_constant(D)
    L0 = _exact_Lp(phi, v, D)
    for _ in range(3):
        d = rng.normal(size=D); d -= d.mean()          # efficient perturbation
        assert np.isclose(_exact_Lp(phi + d, v, D) - L0, 4 * a * d @ d, rtol=1e-9, atol=1e-12)


def test_pairwise_game_has_zero_paired_noise_and_certificate_covers():
    rng = np.random.default_rng(1); D = 8
    v, phi = _game(D, rng, third=0.0)
    assert _exact_Lp(phi, v, D) < 1e-18
    S = draw_heads(D, 400, rng)
    w = np.array([[v(s) - v(~s) for s in S]])
    delta = np.array([v(np.ones(D, bool)) - v(np.zeros(D, bool))])
    F = phi[None] + rng.normal(scale=0.3, size=(1, D))
    c = certificate_paired(F, delta, S, w)
    assert ((F - phi) ** 2).sum() <= c["U"][0] + 1e-9


def test_anytime_zero_budget_is_scpc_and_converges():
    rng = np.random.default_rng(2); D = 6
    v, phi = _game(D, rng, third=0.0)
    delta = np.array([phi.sum()])
    m0 = phi[None] + rng.normal(scale=0.5, size=(1, D)); m0 += (delta - m0.sum()) / D
    S = draw_heads(D, 300, rng); w = np.array([[v(s) - v(~s) for s in S]])
    path = anytime_scpc(m0, np.eye(D), S, w, 1e-3, [0, 300])
    assert np.allclose(path[0], m0)
    assert np.linalg.norm(path[300] - phi) < 1e-2
    ks = kernelshap_path(S, w, delta, [300])[300]
    assert np.linalg.norm(ks - phi) < 1e-6
    gap = paired_gap_p(path[0], path[300], delta, S, w)
    assert gap[0] > 0
