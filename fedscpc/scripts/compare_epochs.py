"""Detector-training sensitivity: compare two result folders on the same dataset/seeds (paired by unit), e.g. the
registered runs (2 local epochs) vs a re-run with FedLENS's 10 local epochs.
    python scripts/compare_epochs.py --a RESULTS --b EP10 --stage confirm --dataset edge_iiotset
"""
import argparse
import glob
import json

import numpy as np
import pandas as pd

import _common  # noqa: F401
from fedscpc.analysis.stats import hboot_mean, load_long, paired, unit_table

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True, help="results folder, e.g. 2 local epochs")
ap.add_argument("--b", required=True, help="results folder, e.g. 10 local epochs")
ap.add_argument("--stage", default="confirm")
ap.add_argument("--dataset", required=True)
ap.add_argument("--labels", nargs=2, default=["epochs2", "epochs10"])
a = ap.parse_args()
U = {}
det_acc = {}
for lab, folder in zip(a.labels, [a.a, a.b]):
    long, runs = load_long(folder, a.stage)
    long = long[long.dataset == a.dataset]
    U[lab] = unit_table(long)
    det_acc[lab] = {r["detector"] + f"_s{r['seed']}": r["detector_metrics"]["balanced_acc_test"]
                    for r in runs if r["dataset"] == a.dataset}
seeds = sorted(set(U[a.labels[1]].seed))
U[a.labels[0]] = U[a.labels[0]][U[a.labels[0]].seed.isin(seeds)]
print(f"{a.dataset}: seeds {seeds}")
for det in ["direct", "distilled"]:
    print(f"\n== {det} detector | balanced accuracy:",
          {lab: round(np.mean([v for k, v in det_acc[lab].items() if k.startswith(det) and int(k.split('_s')[1]) in seeds]), 3)
           for lab in a.labels})
    rows = []
    for m in ["zero_shot", "finetune", "fedlens_x", "fedlens_h", "fedlens_lite", "scpc_tau_a_m4", "scpc_tau_b_m4"]:
        rows.append({"method": m, **{lab: U[lab][(U[lab].detector == det) & (U[lab].method == m)].cos.mean()
                                     for lab in a.labels}})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for lab in a.labels:
        ud = U[lab][U[lab].detector == det]
        for x, y in [("fedlens_h", "fedlens_x"), ("fedlens_lite", "fedlens_x"), ("scpc_tau_a_m4", "fedlens_h")]:
            d = paired(ud, x, y)
            est, lo, hi = hboot_mean(d, "diff", n_boot=2000)
            print(f"  [{lab}] {x} - {y}: {est:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={len(d)})")
print("\nFedLENS phase II (published, pooled over 3 datasets, seeds 10-14): fedlens_h - fedlens_x = -0.002 (direct), "
      "+0.008 (distilled); fedlens_lite - fedlens_x = -0.024 (direct), +0.0006 (distilled).")
