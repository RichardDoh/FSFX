#!/usr/bin/env python3
"""Revision analyses requested by the reviewers (secondary; not part of the registered A5 tests).

    python scripts/analyse_revision.py --results REVISION_FOLDER [--registered REGISTERED_FOLDER]
                                       [--scaling SCALING_FOLDER] --out OUT_DIR

Writes CSV tables and a summary JSON:
  fedshap_same_background  SCPC vs Fed-SHAP scored with the reference background B
  compute_matched          SCPC vs FedLENS-lite + the same m probes (scalar blend) and vs the probe-space kernel
  p4_misrouted             end-to-end quality on misrouted known-type alerts only, with counts
  guarantees               per-alert checks of Theorems 2-3 (fraction closer than the prior, bound coverage)
  scaling                  SCPC - FedLENS-h with more clients (if --scaling given)
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import _common  # noqa: F401
from fedscpc.analysis.stats import cluster_signflip_p, hboot_mean, load_long, paired, unit_table

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--registered", default=None)
ap.add_argument("--scaling", default=None)
ap.add_argument("--stage", default="confirm")
ap.add_argument("--primary", default="scpc_tau_a_m4")
ap.add_argument("--out", default="revision_analysis")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
long, runs = load_long(a.results, a.stage)
if long.empty:
    raise SystemExit(f"no {a.stage} results in {a.results}")
u = unit_table(long)
summary = {"n_units": len(runs), "datasets": sorted({r["dataset"] for r in runs})}
m_lock = int(a.primary.rsplit("_m", 1)[1])

def contrast(units, A, B, label):
    rows = []
    for det in sorted(units.detector.unique()):
        uu = units[units.detector == det]
        if A not in set(uu.method) or B not in set(uu.method):
            continue
        d = paired(uu, A, B)
        if d.empty:
            continue
        e, lo, hi = hboot_mean(d, "diff")
        rows.append({"contrast": label, "A": A, "B": B, "detector": det, "diff": e, "ci90_lo": lo, "ci90_hi": hi,
                     "p_signflip_A_gt_B": cluster_signflip_p(d), "n_units": d.groupby(["dataset", "seed"]).ngroups})
        for ds in sorted(d.dataset.unique()):
            dd = d[d.dataset == ds]
            e2, lo2, hi2 = hboot_mean(dd, "diff")
            rows.append({"contrast": label, "A": A, "B": B, "detector": det, "dataset": ds,
                         "diff": e2, "ci90_lo": lo2, "ci90_hi": hi2})
    return rows

# 1. Fed-SHAP with the reference background
fs = [m for m in sorted(u.method.unique()) if m.startswith("fedshap_")]
means = u[u.method.isin(fs + [a.primary, "fedlens_h", "fedlens_lite"])].groupby(["dataset", "detector", "method"])["cos"].mean().unstack()
means.round(4).to_csv(out / "fedshap_same_background_means.csv")
rows = []
for m in fs:
    rows += contrast(u, a.primary, m, f"SCPC - {m}")
pd.DataFrame(rows).to_csv(out / "fedshap_same_background.csv", index=False)

# 2. compute-matched controls
rows = []
for B in [f"combo_lite_ls_m{m_lock}", f"krr_gamma_m{m_lock}", f"scalar_combo_m{m_lock}", "fedlens_lite", "fedlens_h"]:
    rows += contrast(u, a.primary, B, f"SCPC - {B}")
pd.DataFrame(rows).to_csv(out / "compute_matched.csv", index=False)

# 3. P4 on misrouted known alerts
rows = []
for r in runs:
    e2e = r.get("end_to_end") or {}
    pol = e2e.get("policies", {})
    for k, v in pol.items():
        if v.get("known_misrouted") is not None:
            rows.append({"dataset": r["dataset"], "seed": r["seed"], "detector": r["detector"], "policy": k,
                         "cos_known_misrouted": v["known_misrouted"], "n_known_misrouted": e2e.get("n_known_misrouted"),
                         "n_known": e2e.get("n_known")})
p4 = pd.DataFrame(rows)
if not p4.empty:
    p4.to_csv(out / "p4_misrouted_units.csv", index=False)
    base = p4[p4.policy == "unadapted"].set_index(["dataset", "seed", "detector"])["cos_known_misrouted"]
    agg = []
    for pol in sorted(p4.policy.unique()):
        s = p4[p4.policy == pol].set_index(["dataset", "seed", "detector"])["cos_known_misrouted"]
        d = (s - base).dropna().reset_index().rename(columns={"cos_known_misrouted": "diff"})
        for det in sorted(d.detector.unique()):
            dd = d[d.detector == det]
            e, lo, hi = hboot_mean(dd.assign(type="all"), "diff")
            agg.append({"policy": pol, "detector": det, "diff_vs_unadapted": e, "ci90_lo": lo, "ci90_hi": hi,
                        "n_misrouted_total": int(p4[(p4.policy == pol) & (p4.detector == det)]["n_known_misrouted"].sum())})
    pd.DataFrame(agg).to_csv(out / "p4_misrouted.csv", index=False)

# 4. guarantee diagnostics
g = [dict(e["scpc_guarantee"], dataset=r["dataset"], detector=r["detector"])
     for r in runs for e in r["episodes"] if e.get("scpc_guarantee")]
if g:
    gd = pd.DataFrame(g)
    gd.groupby(["dataset", "detector"]).mean(numeric_only=True).round(4).to_csv(out / "guarantees.csv")
    summary["guarantees_pooled"] = gd.mean(numeric_only=True).round(4).to_dict()

# 5. head-to-head on every dataset
h2h = [m for m in u.method.unique() if m.startswith("h2h_")]
if h2h:
    u[u.method.isin(h2h + [a.primary])].groupby(["dataset", "detector", "method"])["cos"].mean().unstack().round(4)\
        .to_csv(out / "h2h_means_by_dataset.csv")

# 6. scaling
if a.scaling:
    ls, rs = load_long(a.scaling, a.stage)
    if not ls.empty:
        us = unit_table(ls)
        rows = contrast(us, a.primary, "fedlens_h", "scaling: SCPC - fedlens_h") + \
               contrast(us, a.primary, "fedlens_lite", "scaling: SCPC - fedlens_lite")
        pd.DataFrame(rows).to_csv(out / "scaling.csv", index=False)
        summary["scaling_clients"] = sorted({r["split"].get("n_clients", r["split"].get("n_sites")) for r in rs})

# 7. model sizes per dataset (from the configuration and each run's feature/category counts)
from fedscpc.utils import load_config
def n_params(sizes):
    return int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])))
sz = []
for r in runs:
    cfg = load_config(r["dataset"], Path(__file__).resolve().parents[1] / "configs")
    D, C = int(r["split"]["n_features_used"]), len(r["split"]["categories"])
    det = n_params([D] + list(cfg["detector"]["hidden"]) + [C])
    exp = n_params([D + C] + list(cfg["explainer"]["hidden"]) + [D])
    nb = int(cfg.get("background", {}).get("n_points", 12)) if isinstance(cfg.get("background"), dict) else 12
    sz.append({"dataset": r["dataset"], "D": D, "C": C, "detector_params": det, "explainer_params": exp,
               "detector_MB_f32": det * 4 / 1e6, "explainer_MB_f32": exp * 4 / 1e6, "background_kB_f32": nb * D * 4 / 1e3,
               "scpc_state_kB_f32_m4": 5 * D * 4 / 1e3})
if sz:
    pd.DataFrame(sz).groupby("dataset").agg(["min", "max"]).round(3).to_csv(out / "model_sizes.csv")

json.dump(summary, open(out / "summary.json", "w"), indent=2, default=float)
for f in sorted(out.glob("*.csv")):
    print(f"\n=== {f.name}"); print(pd.read_csv(f).to_string(max_rows=60))
print(json.dumps(summary, indent=2, default=float))
