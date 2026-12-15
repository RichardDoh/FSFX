"""Head-to-head: SCPC vs published Shapley estimators at matched per-alert budgets (secondary analysis).
    python scripts/analyse_h2h.py --results H2H_FOLDER --stage confirm
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _common  # noqa: F401
from fedscpc.analysis.stats import hboot_mean, load_long, paired, unit_table

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--stage", default="confirm")
a = ap.parse_args()
long, runs = load_long(a.results, a.stage)
if long.empty:
    raise SystemExit("no results")
# "D+2" budgets differ by run (D = features kept for that seed): pool them under one name per estimator
Dkey = {(r["dataset"], r["seed"], r["detector"]): r["split"]["n_features_used"] for r in runs}
def _pool(row):
    m = row["method"]
    if m.startswith("h2h_") and "_b" in m:
        base, b = m.rsplit("_b", 1)
        if b.isdigit() and int(b) == Dkey[(row["dataset"], row["seed"], row["detector"])] + 2:
            return f"{base}_bD+2"
    return m
long["method"] = long.apply(_pool, axis=1)
u = unit_table(long)
ms = {}
for r in runs:
    D_ = r["split"]["n_features_used"]
    for e in r["episodes"]:
        for k, v in (e.get("h2h_ms_per_alert") or {}).items():
            base, b = k.rsplit("_b", 1)
            k = f"{base}_bD+2" if b.isdigit() and int(b) == D_ + 2 else k
            ms.setdefault(k, []).append(v)
ms = {k: float(np.median(v)) for k, v in ms.items()}
D = {r["dataset"]: r["split"]["n_features_used"] for r in runs}
print("datasets:", sorted(u.dataset.unique()), "| features used:", D, "| runs:", len(runs))
rows = []
scpc_budget = {"scpc_tau_a_m4": 10, "scpc_tau_b_m4": 10, "scpc_tau_a_m8": 18, "scpc_tau_b_m8": 18}
others = sorted(m for m in u.method.unique() if m.startswith("h2h_"))
for det in ["direct", "distilled"]:
    ud = u[u.detector == det]
    for m in list(scpc_budget) + ["fedlens_lite", "fedlens_h", "zero_shot", "fedshap_default"] + others:
        g = ud[ud.method == m]
        if len(g):
            rows.append({"detector": det, "method": m, "mean_cos": g.cos.mean(), "ms_per_alert": ms.get(m, np.nan)})
tab = pd.DataFrame(rows).pivot_table(index="method", columns="detector", values="mean_cos").round(3)
tab["ms_per_alert"] = [ms.get(m, np.nan) for m in tab.index]
print("\nMean cosine with reference (unit = new type), and median ms per alert for the shapiq baselines:")
print(tab.sort_values("direct", ascending=False).to_string())
print("\nPaired differences, SCPC minus baseline at the SAME or LARGER baseline budget (90% hierarchical CI):")
out = []
for det in ["direct", "distilled"]:
    ud = u[u.detector == det]
    for sc, b in [("scpc_tau_a_m4", 10), ("scpc_tau_a_m8", 18)]:
        for m in others:
            tag = m.rsplit("_b", 1)[1]
            bb = 999 if tag == "D+2" else int(tag)
            if bb < b:
                continue
            d = paired(ud, sc, m)
            if len(d) == 0:
                continue
            est, lo, hi = hboot_mean(d, "diff", n_boot=2000)
            out.append({"detector": det, "scpc": sc, "baseline": m, "budget_scpc": b, "budget_baseline": bb,
                        "diff": est, "ci_lo": lo, "ci_hi": hi, "frac_scpc_better": float((d["diff"] > 0).mean()),
                        "n_units": len(d)})
o = pd.DataFrame(out)
print(o.round(4).to_string(index=False))
Path(a.results, "analysis").mkdir(exist_ok=True)
tab.to_csv(Path(a.results, "analysis", "h2h_means.csv"))
o.to_csv(Path(a.results, "analysis", "h2h_paired.csv"), index=False)
print("\nsaved", Path(a.results, "analysis"))
