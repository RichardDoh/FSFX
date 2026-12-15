import numpy as np
import pandas as pd

from fedscpc.analysis.hypotheses import decide_lock
from fedscpc.analysis.stats import hboot_mean, holm
from fedscpc.corrections import KRRCorrection, sqdist


def test_krr_loo_closed_form_equals_refits():
    rng = np.random.default_rng(0)
    E, R = rng.normal(size=(15, 3)), rng.normal(size=(15, 4))
    k = KRRCorrection(E, R, 0.1, [1.0])
    K = np.exp(-sqdist(E, E) / (2 * k.ell ** 2))
    bf = np.zeros_like(R)
    for i in range(15):
        keep = np.arange(15) != i
        a = np.linalg.solve(K[np.ix_(keep, keep)] + 0.1 * np.eye(14), R[keep])
        bf[i] = R[i] - K[i, keep] @ a
    assert np.allclose(bf, k.loo, atol=1e-8)


def test_krr_c_zero_is_off():
    rng = np.random.default_rng(1)
    k = KRRCorrection(rng.normal(size=(5, 2)), rng.normal(size=(5, 3)), 0.1, [0.0])
    assert np.allclose(k(rng.normal(size=(4, 2))), 0)


def test_hboot_ci_contains_estimate():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"dataset": np.repeat(["a", "b"], 50), "seed": np.tile(np.repeat(range(5), 10), 2),
                       "diff": rng.normal(0.05, 0.02, 100)})
    est, lo, hi = hboot_mean(df, "diff", n_boot=500)
    assert lo < est < hi and lo > 0


def test_holm_monotone_and_bounded():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == 0.03 and adj["c"] == 0.06 and adj["b"] == 0.06


def test_lock_picks_simplest_within_tolerance():
    rows = []
    for meth, val in [("scpc_tau_a_m4", 0.90), ("scpc_tau_b_m4", 0.896), ("scpc_tau_a_m8", 0.904),
                      ("scpc_tau_b_m8", 0.905)]:
        for ds in ["d1", "d2"]:
            rows.append({"dataset": ds, "seed": 100, "detector": "direct", "type": "t", "rep": 0, "K": 5,
                         "method": meth, "cos": val})
    dec = decide_lock(pd.DataFrame(rows))
    assert dec["locked"]["method"] == "scpc_tau_a_m4"
