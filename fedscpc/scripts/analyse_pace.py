#!/usr/bin/env python3
"""Amendment A7 analysis (PREREGISTRATION_A7.md): PACE hypotheses H1-H4 plus secondary results.

    python scripts/analyse_pace.py --results A7_FOLDER [--stage confirm] [--out A7_FOLDER/analysis_pace]

Writes pace_hypotheses.json, table_pace_means.csv, table_pace_contrasts.csv, table_pace_e2e.csv,
table_pace_diagnostics.csv and fig_pace.pdf/.png (cosine against mean probes per alert).
Every number comes from the result files in --results.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import _common  # noqa: F401
from fedscpc.analysis.stats import cluster_signflip_p, hboot_mean, holm, load_long, paired, unit_table

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--stage", default="confirm")
ap.add_argument("--out", default=None)
a = ap.parse_args()
out = Path(a.out or Path(a.results) / "analysis_pace"); out.mkdir(parents=True, exist_ok=True)

long, runs = load_long(a.results, a.stage)
if long.empty:
    raise SystemExit(f"no {a.stage} results in {a.results}")
U = unit_table(long)
CONF = ["direct", "distilled"]
Uc = U[U.detector.isin(CONF)]


def contrast(units, x, y, shift=0.0):
    d = paired(units, x, y)
    if d.empty:
        return None
    e, lo, hi = hboot_mean(d, "diff")
    return {"a": x, "b": y, "n_units": int(len(d)), "mean": e, "ci90_lo": lo, "ci90_hi": hi,
            "p_one_sided": cluster_signflip_p(d, "diff", shift=shift)}


# ---------------- confirmatory H1-H3
H = {"H1": contrast(Uc, "pace_b2", "pace_rand_b2"),
     "H2": contrast(Uc, "pace_b2", "pace_unif_b2")}
for det in CONF:
    H[f"H3_{det}"] = contrast(U[U.detector == det], "pace_b2", "fedlens_lite")

# ---------------- H4: end-to-end, misrouted known alerts, unit = run
rows = []
for r in runs:
    pol = (r.get("end_to_end") or {}).get("policies", {})
    p, u0 = pol.get("pace_b2_routed", {}), pol.get("unadapted", {})
    if r["detector"] in CONF and p.get("known_misrouted") is not None and u0.get("known_misrouted") is not None:
        rows.append({"dataset": r["dataset"], "seed": r["seed"], "detector": r["detector"],
                     "diff": p["known_misrouted"] - u0["known_misrouted"]})
d4 = pd.DataFrame(rows)
if len(d4):
    e, lo, hi = hboot_mean(d4, "diff")
    H["H4"] = {"a": "pace_b2_routed (known misrouted)", "b": "unadapted", "n_units": int(len(d4)), "mean": e,
               "ci90_lo": lo, "ci90_hi": hi, "p_one_sided": cluster_signflip_p(d4, "diff", shift=0.01), "margin": 0.01}
else:
    H["H4"] = None

pv = {k: v["p_one_sided"] for k, v in H.items() if v}
adj = holm(pv)
for k, v in H.items():
    if v:
        v["p_holm"] = adj[k]
        lo_need = -0.01 if k == "H4" else 0.0
        v["supported"] = bool(v["p_holm"] < 0.05 and v["ci90_lo"] > lo_need)
verdict = {"H1": H["H1"] and H["H1"]["supported"], "H2": H["H2"] and H["H2"]["supported"],
           "H3": all(H[f"H3_{d}"] and H[f"H3_{d}"]["supported"] for d in CONF),
           "H4": H["H4"] and H["H4"]["supported"]}

# ---------------- secondary contrasts (not confirmatory)
SEC = [("pace_b2", "scpc_tau_b_m4", 0.01), ("pace_b1", "pace_rand_b1", 0), ("pace_b1", "pace_unif_b1", 0),
       ("pace_b4", "pace_rand_b4", 0), ("pace_b4", "pace_unif_b4", 0), ("pace_b2", "pace_s1_b2", 0),
       ("pace_b2", "pace_x_b2", 0), ("pace_b2", "pace_h_b2", 0), ("pace_b1", "fedlens_lite", 0),
       ("pace_b2", "corr_loo_space", 0), ("pace_b2", "scpc_tau_b_m2", 0)]
sec = []
for det in sorted(U.detector.unique()):
    for x, y, sh in SEC:
        c = contrast(U[U.detector == det], x, y, sh)
        if c:
            sec.append({"detector": det, "shift": sh, **c})
for (x, y, sh) in [("pace_b2", "pace_rand_b2", 0), ("pace_b2", "pace_unif_b2", 0)]:
    for K in sorted(long.K.unique()):
        c = contrast(unit_table(long[long.detector.isin(CONF)], K=K), x, y, sh)
        if c:
            sec.append({"detector": f"direct+distilled, K={K}", "shift": sh, **c})
con = pd.DataFrame([{"family": "confirmatory", "id": k, **v} for k, v in H.items() if v] +
                   [{"family": "secondary", **r} for r in sec])
con.to_csv(out / "table_pace_contrasts.csv", index=False)

# ---------------- means and mean probes per alert
SHOW = ["zero_shot", "fedlens_lite", "corr_loo_space", "pace_b1", "pace_rand_b1", "pace_b2", "pace_rand_b2",
        "pace_unif_b2", "pace_s1_b2", "pace_b4", "pace_rand_b4", "scpc_tau_b_m2", "scpc_tau_b_m4", "scpc_tau_b_m8",
        "scpc_tau_b_m16"]
means = (U[U.method.isin(SHOW)].groupby(["detector", "dataset", "method"]).cos.mean().unstack("method")
         .reindex(columns=[m for m in SHOW if m in set(U.method)]).round(4))
means.to_csv(out / "table_pace_means.csv")

diag = []
for r in runs:
    for e in r["episodes"]:
        p = e.get("pace") or {}
        for sp, rec in p.items():
            if sp == "err0" or not isinstance(rec, dict):
                continue
            row = {"dataset": r["dataset"], "seed": r["seed"], "detector": r["detector"], "type": e["type"],
                   "K": e["K"], "space": sp, "spearman_s_err0": rec.get("spearman_s_err0"),
                   "s_median": float(np.median(rec["s"])), "s_frac_at_clip": float(np.mean(np.array(rec["s"]) >= 99.999))}
            for tag in ("b1", "b2", "b4"):
                if tag in rec:
                    row[f"mean_m_{tag}"] = rec[tag]["mean_m"]
            diag.append(row)
dg = pd.DataFrame(diag)
dg.to_csv(out / "table_pace_diagnostics.csv", index=False)
dsum = (dg.groupby(["detector", "space"])[["spearman_s_err0", "s_median", "s_frac_at_clip", "mean_m_b1", "mean_m_b2",
                                          "mean_m_b4"]].mean().round(3)) if len(dg) else pd.DataFrame()

e2e = []
for r in runs:
    ee = r.get("end_to_end") or {}
    pol = ee.get("policies", {})
    for k, v in pol.items():
        if k.startswith("pace") or k in ("unadapted", "fedlens_lite_routed", "scpc_tau_b_routed", "scpc_tau_a_routed",
                                         "fedlens_lite_oracle", "scpc_tau_b_oracle"):
            e2e.append({"dataset": r["dataset"], "seed": r["seed"], "detector": r["detector"], "policy": k, **v})
    for k, v in (r.get("pace_e2e") or {}).items():
        e2e.append({"dataset": r["dataset"], "seed": r["seed"], "detector": r["detector"], "policy": f"pace_alloc_{k}", **v})
pd.DataFrame(e2e).to_csv(out / "table_pace_e2e.csv", index=False)

# ---------------- figure: cosine against mean probes per alert (direct and distilled)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(CONF), figsize=(7.0, 2.6), sharey=True)
    for ax, det in zip(np.atleast_1d(axes), CONF):
        ud = U[U.detector == det]
        mc = lambda m: ud[ud.method == m].cos.mean()
        mm = dg[(dg.detector == det) & (dg.space == "g")] if len(dg) else pd.DataFrame()
        scpc_x = [0, 2, 4, 8, 16]
        scpc_y = [mc("corr_loo_space")] + [mc(f"scpc_tau_b_m{m}") for m in scpc_x[1:]]
        ax.plot(scpc_x, scpc_y, "o-", color="#4a5568", lw=1.2, ms=3.5, label="FedLENS (m=0) → SCPC, uniform m")
        for b, mk in [(1, "s"), (2, "D"), (4, "^")]:
            xb = float(mm[f"mean_m_b{b}"].mean()) if len(mm) and f"mean_m_b{b}" in mm else b
            ax.plot([xb], [mc(f"pace_b{b}")], mk, color="#c2410c", ms=6, label="PACE (adaptive)" if b == 1 else None)
            ax.plot([xb], [mc(f"pace_rand_b{b}")], mk, mfc="none", color="#2563eb", ms=6,
                    label="random allocation" if b == 1 else None)
        ax.axhline(mc("fedlens_lite"), color="#9ca3af", lw=0.8, ls=":", label="FedLENS-lite")
        ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0", "1", "2", "4", "8", "16"])
        ax.set_xlabel("mean paired probes per alert"); ax.set_title(f"{det} detector", fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
    np.atleast_1d(axes)[0].set_ylabel("cosine to reference")
    np.atleast_1d(axes)[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_pace.{ext}", dpi=300)
except Exception as ex:  # figure is optional
    print("figure skipped:", ex)

summary = {"n_runs": len(runs), "seeds": sorted({r["seed"] for r in runs}),
           "detectors": sorted({r["detector"] for r in runs}), "verdict": verdict, "confirmatory": H,
           "diagnostics_mean": json.loads(dsum.reset_index().to_json(orient="records")) if len(dsum) else []}
json.dump(summary, open(out / "pace_hypotheses.json", "w"), indent=1, default=float)

pd.set_option("display.width", 200)
print("== A7 confirmatory (Holm over H1-H4) ==")
for k, v in H.items():
    if v:
        print(f"{k:13s} {v['a']} - {v['b']}: {v['mean']:+.4f} [{v['ci90_lo']:+.4f}, {v['ci90_hi']:+.4f}] "
              f"p={v['p_one_sided']:.4g} holm={v['p_holm']:.4g} -> {'SUPPORTED' if v['supported'] else 'not supported'}")
    else:
        print(f"{k:13s} no data")
print("verdict:", verdict)
print("\n== mean cosine ==\n", means.to_string())
if len(dsum):
    print("\n== diagnostics (s calibration, probes per alert) ==\n", dsum.to_string())
print("\nwrote", out)
