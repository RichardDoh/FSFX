"""Shapley estimators against exact enumeration on detectors with known structure."""
import numpy as np
import torch

from fedscpc.shapley import (GameEvaluator, exact_shapley, kernel_shap, paired_probe_values, permutation_shap,
                             shapley_kernel_masks)
from fedscpc.scpc import design_rows


class QuadDetector:
    """'Probability' column 1 = a quadratic polynomial: its interventional games have order <= 2."""
    def __init__(self, D, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.a = torch.randn(D, generator=g)
        self.Q = torch.triu(torch.randn(D, D, generator=g), 1)
        self.device = torch.device("cpu")

    def proba_t(self, X):
        v = X @ self.a + ((X @ self.Q) * X).sum(1)
        return torch.stack([torch.zeros_like(v), v], 1)


class CubicDetector(QuadDetector):
    def proba_t(self, X):
        v = X @ self.a + X[:, 0] * X[:, 1] * X[:, 2] * 2.0
        return torch.stack([torch.zeros_like(v), v], 1)


def setup(det_cls=QuadDetector, D=6, n=4, nb=3, seed=0):
    rng = np.random.default_rng(seed)
    det = det_cls(D, seed)
    ev = GameEvaluator(det, rng.normal(size=(nb, D)), batch_rows=5000)
    X = rng.normal(size=(n, D))
    return ev, X, np.ones(n, int), rng


def test_permutation_converges_and_is_efficient():
    ev, X, t, rng = setup()
    ex = exact_shapley(ev, X, t)
    pm = permutation_shap(ev, X, t, 2000, rng)
    assert np.abs(pm - ex).max() < 0.05 * np.abs(ex).max()
    V = ev.values(X, t, np.array([np.zeros(6, bool), np.ones(6, bool)]))
    assert np.allclose(pm.sum(1), V[:, 1] - V[:, 0], atol=1e-5)      # exact efficiency (float32 evals)


def test_permutation_exact_for_quadratic_with_antithetic_pairs():
    # order-2 games: an antithetic pair of permutations already gives the exact Shapley value
    ev, X, t, rng = setup()
    assert np.allclose(permutation_shap(ev, X, t, 2, rng), exact_shapley(ev, X, t), atol=1e-4)


def test_kernel_shap_close_to_exact():
    ev, X, t, rng = setup(CubicDetector)
    ex = exact_shapley(ev, X, t)
    ks = kernel_shap(ev, X, t, 400, rng)
    assert np.abs(ks - ex).max() < 0.1 * np.abs(ex).max() + 1e-6


def test_paired_probes_exact_for_order2_and_not_for_order3():
    for cls, exact in [(QuadDetector, True), (CubicDetector, False)]:
        ev, X, t, rng = setup(cls)
        ex = exact_shapley(ev, X, t)
        S = shapley_kernel_masks(6, 20, rng, paired=False)
        W = paired_probe_values(ev, X, t, S)
        err = np.abs(W - ex @ design_rows(S).T).max()
        assert (err < 1e-4) if exact else (err > 1e-3)


def test_shapley_kernel_masks_proper_and_paired():
    rng = np.random.default_rng(1)
    M = shapley_kernel_masks(9, 50, rng, paired=True)
    s = M.sum(1)
    assert ((s >= 1) & (s <= 8)).all()
    assert (M[0::2] == ~M[1::2]).all()
