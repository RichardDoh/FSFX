"""Amendment A6 analysis (PREREGISTRATION_A6.md): anytime SCPC, reference-free certificate, certified switching.
    python scripts/analyse_a6.py --results A6_FOLDER [--stage confirm] [--out A6_FOLDER/analysis]
Every number it prints or writes is computed from the result files in A6_FOLDER.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import _common  # noqa: F401
from fedscpc.analysis.stats import cluster_signflip_p, hboot_mean, holm, load_long, paired, unit_table

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--stage", default="confirm")
ap.add_argument("--out", default=None)
ap.add_argument("--boot", type=int, default=4000)
a = ap.parse_args()
out = Path(a.out or Path(a.results) / "analysis_a6"); out.mkdir(parents=True, exist_ok=True)
long, runs = load_long(a.results, a.stage)
runs = [r for r in runs if any(e.get("a6") for e in r["episodes"])]
if not runs:
    raise SystemExit(f"No A6 episodes under {a.results}/{a.stage}: was the a6 profile used?")
print(f"{len(runs)} units with A6 episodes:", sorted({(r['dataset'], r['detector']) for r in runs}))
ep0 = next(e["a6"] for r in runs for e in r["episodes"] if e.get("a6"))
SC = ep0["start_cost_scpc"]; OFF = (SC - 2) // 2       # anytime with n pairs costs SC + 2n = KernelSHAP with n + OFF pairs
u = unit_table(long[long.method.str.startswith("a6_") | long.method.isin(ep0["cert"].keys())])
res = {"n_units": len(runs), "start_cost_scpc": SC}

def test(diff_df, shift=0.0):
    if diff_df is None or len(diff_df) == 0:
        return {"est": np.nan, "ci90": [np.nan, np.nan], "p": 1.0, "n_types": 0, "note": "budget not in results"}
    est, lo, hi = hboot_mean(diff_df, "diff", n_boot=a.boot)
    p = cluster_signflip_p(diff_df, "diff", shift=shift)
    return {"est": est, "ci90": [lo, hi], "p": p, "n_types": int(len(diff_df))}

# ---------------- H1 / H2: anytime SCPC vs paired KernelSHAP at equal coalition cost
curve = []
for (ds, det), g in u.groupby(["dataset", "detector"]):
    for m in sorted({x for x in g.method if x.startswith("a6_any_p")}, key=lambda s: int(s.split("_p")[1])):
        n = int(m.split("_p")[1]); k = f"a6_ksp_p{n + OFF}"
        d = paired(g, m, k) if k in set(g.method) else None
        curve.append({"dataset": ds, "detector": det, "pairs_anytime": n, "cost": SC + 2 * n,
                      "anytime_cos": float(g[g.method == m].cos.mean()),
                      "ksp_cos": float(g[g.method == k].cos.mean()) if d is not None else np.nan,
                      "diff": float(d["diff"].mean()) if d is not None and len(d) else np.nan})
curve = pd.DataFrame(curve); curve.to_csv(out / "table_a6_anytime_vs_kernelshap.csv", index=False)
H1 = test(paired(u, "a6_any_p16", f"a6_ksp_p{16 + OFF}"))
H2 = test(paired(u, "a6_any_p512", f"a6_ksp_p{512 + OFF}"), shift=0.005)

# ---------------- alert-level certificate records
rows, gaps, adap = [], [], []
for r in runs:
    for e in r["episodes"]:
        A = e.get("a6")
        if not A:
            continue
        key = dict(dataset=r["dataset"], seed=r["seed"], detector=r["detector"], type=e["type"], rep=e["rep"])
        for m, c in A["cert"].items():
            for i in range(len(c["U"])):
                rows.append({**key, "method": m, "alert": i, "U": c["U"][i], "e2_point": c["e2_point"][i],
                             "e2_true": c["e2_true"][i], "ccb": c["ccb"][i], "cos_true": c["cos_true"][i],
                             "ccb_unpaired": c.get("ccb_unpaired", [np.nan] * len(c["U"]))[i]})
        for pair, g in A["gaps"].items():
            for i in range(len(g["est"])):
                gaps.append({**key, "pair": pair, "est": g["est"][i], "true": g["true"][i]})
        for nm, g in A["adaptive"].items():
            for i in range(len(g["cost"])):
                adap.append({**key, "policy": nm, "cost": g["cost"][i], "certified": g["certified"][i],
                             "ccb": g["ccb"][i], "cos_true": g["cos_true"][i]})
C, G, AD = pd.DataFrame(rows), pd.DataFrame(gaps), pd.DataFrame(adap)
C["covered"] = C.e2_true <= C.U
C["ccb_valid"] = (C.ccb <= C.cos_true + 1e-12) | (C.ccb < 0)

# ---------------- H3: validity of the certificate (pre-registered methods)
cert_methods = [m for m in ep0["cert"] if m != "reference" and not m.startswith("a6_")]
cov = C.groupby("method").agg(coverage=("covered", "mean"), ccb_valid=("ccb_valid", "mean"),
                              mean_ccb=("ccb", lambda x: float(np.mean(np.clip(x, 0, 1)))),
                              certified_frac=("ccb", lambda x: float((x >= 0).mean())),
                              mean_ccb_unpaired=("ccb_unpaired", lambda x: float(np.nanmean(np.clip(x, 0, 1)))),
                              mean_cos_true=("cos_true", "mean"), n_alerts=("U", "size")).reset_index()
cov.to_csv(out / "table_a6_certificate.csv", index=False)
pre = C[C.method.isin(cert_methods)]
H3 = {"pooled_coverage": float(pre.covered.mean()),
      "min_method_coverage": float(pre.groupby("method").covered.mean().min()),
      "per_method": pre.groupby("method").covered.mean().to_dict(),
      "spearman_ccb_vs_true_cos": float(spearmanr(pre.ccb.clip(0, 1), pre.cos_true).correlation)}
H3["supported"] = bool(H3["pooled_coverage"] >= 0.95 and H3["min_method_coverage"] >= 0.90)

# ---------------- H4: reference-free ranking of explainers
rk = []
for (ds, sd, det), g in pre.groupby(["dataset", "seed", "detector"]):
    mm = g.groupby("method")[["e2_point", "e2_true"]].mean()
    if len(mm) >= 3:
        rk.append({"dataset": ds, "seed": sd, "detector": det, "rho": float(spearmanr(mm.e2_point, mm.e2_true).correlation)})
rk = pd.DataFrame(rk); rk.to_csv(out / "table_a6_ranking.csv", index=False)
est, lo, hi = hboot_mean(rk, "rho", n_boot=a.boot)
H4 = {"mean_rho": est, "ci90": [lo, hi], "n_units": len(rk), "supported": bool(est >= 0.8 and lo > 0.5)}
G["agree"] = np.sign(G.est) == np.sign(G.true)
H4["gap_sign_agreement"] = G.groupby("pair").agree.mean().to_dict()
H4["gap_corr"] = {p: float(np.corrcoef(g.est, g.true)[0, 1]) for p, g in G.groupby("pair")}

# ---------------- H5: certificate-driven switching (target 0.95): anytime SCPC vs KernelSHAP from scratch
AD.to_csv(out / "a6_adaptive_alerts.csv", index=False)
pol = AD.groupby("policy").agg(mean_cost=("cost", "mean"), certified=("certified", "mean"),
                               mean_cos_true=("cos_true", "mean"),
                               ccb_valid=("ccb", lambda x: np.nan)).reset_index()
cert_ok = AD[AD.certified == 1]
pol["ccb_valid_certified"] = pol.policy.map(cert_ok.assign(v=cert_ok.ccb <= cert_ok.cos_true + 1e-12).groupby("policy").v.mean())
pol.drop(columns="ccb_valid").to_csv(out / "table_a6_switching.csv", index=False)
ut = AD.groupby(["dataset", "seed", "detector", "type", "policy"], as_index=False).cost.mean()
A_ = ut[ut.policy == "anytime_t0.95"].set_index(["dataset", "seed", "detector", "type"]).cost
K_ = ut[ut.policy == "ksp_t0.95"].set_index(["dataset", "seed", "detector", "type"]).cost
dd = pd.concat([A_.rename("a"), K_.rename("b")], axis=1).dropna()
dd["diff"] = np.log(dd["b"]) - np.log(dd["a"])          # > 0: anytime SCPC certifies more cheaply
H5 = test(dd.reset_index())
H5["cost_ratio_anytime_over_ksp"] = float(np.exp(-H5["est"]))

ph = holm({"H1": H1["p"], "H2": H2["p"], "H5": H5["p"]})
for k, h in [("H1", H1), ("H2", H2), ("H5", H5)]:
    h["p_holm"] = ph[k]
    lo_ok = bool(np.isfinite(h["ci90"][0]) and h["ci90"][0] > (-0.005 if k == "H2" else 0))
    h["supported"] = bool(ph[k] < 0.05 and lo_ok)
res.update({"H1_anytime_beats_kernelshap_at_42": H1, "H2_noninferior_at_1034": H2, "H3_certificate_valid": H3,
            "H4_reference_free_ranking": H4, "H5_switching_cheaper": H5})
json.dump(res, open(out / "a6_hypotheses.json", "w"), indent=2, default=float)

# ---------------- figure: error vs coalition evaluations, and certificate calibration
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C1, C2, GRAY, INK2 = "#257de0", "#f47230", "#8a8a8a", "#666666"
DS = {"cic_iiot2025": "CIC IIoT 2025", "ciciomt2024": "CICIoMT2024", "edge_iiotset": "Edge-IIoTset"}
pan = sorted({(d, t) for d, t in zip(curve.dataset, curve.detector)})
fig, axs = plt.subplots(1, len(pan) + 1, figsize=(2.6 * (len(pan) + 1), 2.6))
for ax, (ds, det) in zip(axs, pan):
    g = curve[(curve.dataset == ds) & (curve.detector == det)].sort_values("cost")
    ax.plot(g.cost, 1 - g.anytime_cos, "-o", ms=3, color=C1, label="anytime SCPC")
    ax.plot(g.cost, 1 - g.ksp_cos, "-s", ms=3, color=C2, label="paired KernelSHAP")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"{DS.get(ds, ds)}\n{det}", fontsize=8)
    ax.set_xlabel("coalition evaluations / alert", fontsize=7); ax.tick_params(labelsize=6, colors=INK2)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("1 - cosine to reference", fontsize=7); axs[0].legend(fontsize=6, frameon=False)
ax = axs[-1]
s = pre.sample(min(len(pre), 4000), random_state=0)
ax.scatter(s.cos_true, s.ccb.clip(-0.05, 1), s=3, alpha=0.3, color=C1, lw=0)
ax.plot([0, 1], [0, 1], color=GRAY, lw=0.8); ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1)
ax.set_xlabel("cosine to reference", fontsize=7); ax.set_ylabel("certified cosine bound", fontsize=7)
ax.set_title("certificate vs truth\n(below the line = valid)", fontsize=8); ax.tick_params(labelsize=6, colors=INK2)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(out / "fig_a6.pdf"); fig.savefig(out / "fig_a6.png", dpi=200)

print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk not in ("per_method",)} if isinstance(v, dict) else v)
                  for k, v in res.items()}, indent=1, default=lambda x: round(float(x), 4)))
print("\ncertificate table:\n", cov.round(3).to_string(index=False))
print("\nswitching table:\n", pol.drop(columns="ccb_valid").round(3).to_string(index=False))
print("\nwritten to", out)
