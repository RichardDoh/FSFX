import numpy as np, pandas as pd
from fedscpc.analysis.stats import cluster_signflip_p


def _df(effect, k=8, n=5, seed=0):
    r = np.random.default_rng(seed)
    rows = [{"dataset": "d", "seed": s, "type": t, "diff": effect + r.normal(0, 0.01)} for s in range(k) for t in range(n)]
    return pd.DataFrame(rows)


def test_signflip_detects_clear_effect():
    assert cluster_signflip_p(_df(0.05)) == 1 / 2 ** 8


def test_signflip_null_not_significant():
    ps = [cluster_signflip_p(_df(0.0, seed=s)) for s in range(20)]
    assert np.mean(np.array(ps) < 0.05) <= 0.2


def test_signflip_shift_for_noninferiority():
    # effect -0.005 is non-inferior at margin 0.01: shift by +0.01 makes it clearly positive
    assert cluster_signflip_p(_df(-0.005), shift=0.01) < 0.05
    assert cluster_signflip_p(_df(-0.005)) > 0.5
