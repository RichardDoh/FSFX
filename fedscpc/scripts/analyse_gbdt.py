#!/usr/bin/env python3
"""Third-detector analysis (GBDT detector; secondary, not pre-registered).

    python scripts/analyse_gbdt.py --results GBDT_FOLDER [--registered REGISTERED_FOLDER] --out OUT_DIR

Writes table_gbdt_means.csv (mean cosine per dataset and method), table_gbdt_contrasts.csv
(SCPC minus each comparator, 90% hierarchical-bootstrap CI, one-sided cluster sign-flip p) and gbdt_summary.json.
If --registered is given, the same contrasts for the direct and distilled detectors are added for comparison.
"""
import argparse, json
from pathlib import Path
import pandas as pd
import _common  # noqa: F401
from fedscpc.analysis.stats import cluster_signflip_p, hboot_mean, load_long, paired, unit_table

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--registered", default=None)
ap.add_argument("--stage", default="confirm")
ap.add_argument("--primary", default="scpc_tau_a_m4")
ap.add_argument("--out", default="gbdt_analysis")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
COMP = ["zero_shot", "fedlens_x", "fedlens_h", "fedlens_lite", "corr_x_loo", "fedshap_bgB_256", "fedshap_bgB_default"]
SHOW = [a.primary] + COMP

def units_of(folder):
    long, runs = load_long(folder, a.stage)
    return (unit_table(long) if not long.empty else pd.DataFrame()), runs

u, runs = units_of(a.results)
u = u[u.detector == "gbdt"]
if u.empty:
    raise SystemExit(f"no gbdt {a.stage} results in {a.results}")
frames = [u]
if a.registered:
    r, _ = units_of(a.registered)
    frames.append(r[r.detector.isin(["direct", "distilled"])])
allu = pd.concat(frames)

means = (allu[allu.method.isin(SHOW)].groupby(["detector", "dataset", "method"]).cos.mean()
         .unstack("method").reindex(columns=[m for m in SHOW if m in set(allu.method)]).round(3))
means.to_csv(out / "table_gbdt_means.csv"); print(means.to_string())

rows = []
for det in sorted(allu.detector.unique()):
    ud = allu[allu.detector == det]
    for b in COMP:
        if b not in set(ud.method):
            continue
        d = paired(ud, a.primary, b)
        e, lo, hi = hboot_mean(d, "diff")
        rows.append({"detector": det, "comparison": f"{a.primary} - {b}", "n_units": len(d), "mean": e,
                     "ci90_lo": lo, "ci90_hi": hi, "p_one_sided": cluster_signflip_p(d, "diff")})
con = pd.DataFrame(rows); con.to_csv(out / "table_gbdt_contrasts.csv", index=False)
print(con.round(4).to_string(index=False))
bal = [r["detector_metrics"]["balanced_acc_test"] for r in runs if r.get("detector") == "gbdt"]
summ = {"n_runs": len([r for r in runs if r.get("detector") == "gbdt"]),
        "balanced_acc_test": [min(bal), max(bal)] if bal else None,
        "contrasts": rows}
json.dump(summ, open(out / "gbdt_summary.json", "w"), indent=1, default=float)
print("wrote", out)
