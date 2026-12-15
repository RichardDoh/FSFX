"""Unit-level aggregation and inference.

Unit of analysis: a new attack type within (dataset, seed, detector), averaged over repetitions and K
(as in FedLENS phase II). Windows and episodes are never treated as independent.
Confidence intervals: hierarchical bootstrap, datasets fixed strata, seeds resampled within dataset,
types resampled within seed; pooled estimate is type-weighted.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ["cos", "top5", "spearman", "rel_l2", "deletion", "insertion"]


def load_long(results_dir: str | Path, stage: str) -> tuple[pd.DataFrame, list[dict]]:
    rows, runs = [], []
    for f in sorted(glob.glob(str(Path(results_dir) / stage / "*" / "seed*_*.json"))):
        r = json.load(open(f))
        runs.append(r)
        for e in r["episodes"]:
            for meth, sc in e["methods"].items():
                rows.append({"dataset": r["dataset"], "seed": r["seed"], "detector": r["detector"],
                             "type": e["type"], "rep": e["rep"], "K": e["K"], "method": meth,
                             **{m: sc.get(m, np.nan) for m in METRICS}})
    return pd.DataFrame(rows), runs


def unit_table(long: pd.DataFrame, metric: str = "cos", K: int | None = None) -> pd.DataFrame:
    d = long if K is None else long[long.K == K]
    d = d.dropna(subset=[metric])
    return d.groupby(["dataset", "seed", "detector", "type", "method"], as_index=False)[metric].mean()


def paired(units: pd.DataFrame, a: str, b: str, metric: str = "cos") -> pd.DataFrame:
    key = ["dataset", "seed", "detector", "type"]
    A = units[units.method == a].set_index(key)[metric]
    B = units[units.method == b].set_index(key)[metric]
    j = pd.concat([A.rename("a"), B.rename("b")], axis=1).dropna()
    j["diff"] = j["a"] - j["b"]
    return j.reset_index()


def hboot_mean(df: pd.DataFrame, col: str, n_boot: int = 4000, level: float = 0.90, seed: int = 0,
               strata: str = "dataset", cluster: str = "seed") -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    groups = {}
    for s, ds in df.groupby(strata):
        groups[s] = {c: g[col].to_numpy() for c, g in ds.groupby(cluster)}
    est = float(df[col].mean())
    boots = np.empty(n_boot)
    for b in range(n_boot):
        vals = []
        for s, cl in groups.items():
            keys = list(cl)
            for k in rng.choice(len(keys), len(keys)):
                v = cl[keys[k]]
                vals.append(v[rng.integers(0, len(v), len(v))])
        boots[b] = np.concatenate(vals).mean()
    a = (1 - level) / 2
    return est, float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def wilcoxon_greater(x: np.ndarray, shift: float = 0.0) -> float:
    x = np.asarray(x) + shift
    if len(x) == 0 or np.allclose(x, 0):
        return 1.0
    return float(wilcoxon(x, alternative="greater", zero_method="wilcox").pvalue)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def describe(units: pd.DataFrame, methods: list[str], metric: str = "cos") -> pd.DataFrame:
    rows = []
    for (ds, det), g in units[units.method.isin(methods)].groupby(["dataset", "detector"]):
        for m, gm in g.groupby("method"):
            est, lo, hi = hboot_mean(gm, metric, n_boot=1000)
            rows.append({"dataset": ds, "detector": det, "method": m, "mean": est, "ci_lo": lo, "ci_hi": hi,
                         "n_units": len(gm)})
    return pd.DataFrame(rows)


def cluster_signflip_p(df: pd.DataFrame, col: str = "diff", shift: float = 0.0, strata: str = "dataset",
                       cluster: str = "seed", n_perm: int = 20000, seed: int = 0) -> float:
    """One-sided p-value for mean(col + shift) > 0 by flipping signs of whole clusters (seeds within dataset).

    Units inside a cluster share a detector, explainer and split, so they are not exchangeable individually;
    whole clusters are (under H0 of a symmetric, zero-centred cluster effect). The statistic is the
    type-weighted mean, as in the hierarchical bootstrap. Exact enumeration when there are <= 16 clusters.
    """
    d = df.copy()
    d["_v"] = d[col] + shift
    g = d.groupby([strata, cluster])["_v"].agg(["sum", "count"])
    sums, n = g["sum"].to_numpy(), g["count"].to_numpy().sum()
    obs = sums.sum() / n
    k = len(sums)
    if k <= 16:
        signs = ((np.arange(2 ** k)[:, None] >> np.arange(k)[None, :]) & 1) * 2 - 1
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1, 1], size=(n_perm, k))
    null = (signs * sums).sum(1) / n
    return float((np.sum(null >= obs - 1e-15)) / len(null))
