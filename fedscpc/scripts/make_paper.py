#!/usr/bin/env python3
"""Regenerate every Study-2 table, figure and in-text number of the manuscript from result files.

    python scripts/make_paper.py --registered RESULTS [--sensitivity SENS] [--epochs10 EP10]
                                 [--revision REV] [--scaling SCALE] [--timing timing_server.json]
                                 [--alert-rate alert_rate.json] --out paper_outputs

Nothing here is typed in by hand: every number is computed from the per-run JSON files written by
scripts/run_unit.py. Output: tables/*.csv, figures/*.pdf|png, paper_numbers.json and paper_numbers.md
(the latter lists each manuscript table/paragraph with the numbers that fill it).
Study 1 (FedLENS phase II) numbers come from a different code base and are NOT produced here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _common  # noqa: F401
from fedscpc.analysis.hypotheses import DELTA_NI, decide_lock
from fedscpc.analysis.report import diagnostics_table
from fedscpc.analysis.stats import (METRICS, cluster_signflip_p, hboot_mean, holm, load_long, paired,
                                    unit_table)

ap = argparse.ArgumentParser()
ap.add_argument("--registered", required=True, help="results folder with dev/ and confirm/ (registered A5 run)")
ap.add_argument("--sensitivity", default=None, help="folder with dev/ re-run of CIC IIoT 2025 (fixed code)")
ap.add_argument("--epochs10", default=None)
ap.add_argument("--revision", default=None)
ap.add_argument("--scaling", default=None)
ap.add_argument("--timing", default=None)
ap.add_argument("--alert-rate", default=None)
ap.add_argument("--primary", default=None, help="locked method; default: read from the confirmatory results")
ap.add_argument("--out", default="paper_outputs")
a = ap.parse_args()

OUT = Path(a.out); (OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(exist_ok=True)
NUM = {}
DETS = ["direct", "distilled"]
DSETS = ["cic_iiot2025", "ciciomt2024", "edge_iiotset"]
NAMES = {"cic_iiot2025": "CIC IIoT 2025", "ciciomt2024": "CICIoMT2024", "edge_iiotset": "Edge-IIoTset"}


def ci(d, col="diff"):
    if d is None or len(d) == 0:
        return {"mean": float("nan"), "ci90_lo": float("nan"), "ci90_hi": float("nan")}
    e, lo, hi = hboot_mean(d, col)
    return {"mean": e, "ci90_lo": lo, "ci90_hi": hi}


def contrast(u, A, B, shift=0.0):
    out = {}
    for det in DETS:
        d = paired(u[u.detector == det], A, B)
        if d.empty:
            continue
        out[det] = {**ci(d), "frac_A_better": float((d["diff"] > 0).mean()), "n_units": int(len(d)),
                    "p_signflip": cluster_signflip_p(d, shift=shift)}
    return out


# ------------------------------------------------------------------ registered confirmatory run
long, runs = load_long(a.registered, "confirm")
if long.empty:
    raise SystemExit(f"no confirmatory results in {a.registered}")
u = unit_table(long)
P = a.primary or (runs[0].get("locked") or {}).get("method") or "scpc_tau_a_m4"
m_lock = int(P.rsplit("_m", 1)[1])
NUM["primary_method"] = P
NUM["n_runs"] = len(runs)
NUM["type_units_per_detector"] = {det: int(u[u.detector == det][["dataset", "seed", "type"]].drop_duplicates().shape[0]) for det in DETS}
NUM["type_units_by_dataset"] = u[u.detector == "direct"][["dataset", "seed", "type"]].drop_duplicates().groupby("dataset").size().to_dict()

# Table: confirmatory tests P1-P4 (CI + cluster permutation p, Holm)
tests = {}
for det, lab in [("direct", "P1"), ("distilled", "P2")]:
    d = paired(u[u.detector == det], P, "fedlens_lite")
    tests[f"{lab} {det}"] = (d, 0.0, "superiority")
for det in DETS:
    d = paired(u[u.detector == det], P, "fedlens_h")
    tests[f"P3 {det}"] = (d, DELTA_NI, "noninferiority")
for det in DETS:
    rows = []
    for r in runs:
        e = r.get("end_to_end")
        if r["detector"] != det or not e:
            continue
        x, y = e["policies"].get("scpc_tau_a_routed", {}).get("known"), e["policies"]["unadapted"]["known"]
        if x is not None and y is not None:
            rows.append({"dataset": r["dataset"], "seed": r["seed"], "type": "run", "diff": x - y})
    tests[f"P4 {det}"] = (pd.DataFrame(rows), DELTA_NI, "noninferiority")
res = {}
for k, (d, margin, kind) in tests.items():
    c = ci(d)
    res[k] = {**c, "kind": kind, "margin": margin, "n_units": int(len(d)),
              "frac_scpc_better": float((d["diff"] > 0).mean()),
              "p_signflip": cluster_signflip_p(d, shift=margin),
              "n_clusters": int(d.groupby(["dataset", "seed"]).ngroups)}
adj = holm({k: v["p_signflip"] for k, v in res.items()})
for k in res:
    res[k]["p_holm"] = adj[k]
    crit = res[k]["ci90_lo"] > (-res[k]["margin"] if res[k]["kind"] == "noninferiority" else 0)
    res[k]["supported"] = bool(crit and adj[k] < 0.05)
pd.DataFrame(res).T.to_csv(OUT / "tables" / "table_confirmatory_tests.csv")
NUM["confirmatory"] = res
if a.timing:
    t = json.load(open(a.timing))
    NUM["timing_server"] = {k: v for k, v in t.items()}
    NUM["timing_server"]["alerts_per_s_one_core_m4"] = 1000.0 / t["scpc_m4_ms"]

# Table: mean cosine by dataset and detector
rowsm = ["zero_shot", "nearest_support", "finetune", "fastshap_pp_ft", "fedlens_x", "fedlens_h", "fedlens_lite",
         f"scpc0_m{m_lock}", P, P.replace(f"_m{m_lock}", "_m8"), "fedshap_256", "fedshap_default"]
means = u.groupby(["method", "dataset", "detector"])["cos"].mean().unstack(["dataset", "detector"])
means.reindex([m for m in rowsm if m in means.index]).round(3).to_csv(OUT / "tables" / "table_by_dataset.csv")
cells = {}
for ds in DSETS:
    for det in DETS:
        d = paired(u[(u.detector == det) & (u.dataset == ds)], P, "fedlens_h")
        if len(d):
            cells[f"{ds}/{det}"] = ci(d)
NUM["scpc_minus_fedlens_h_by_cell"] = cells
for K in (1, 5, 10):
    uk = unit_table(long, K=K)
    NUM[f"scpc_minus_fedlens_h_K{K}"] = {det: ci(paired(uk[uk.detector == det], P, "fedlens_h")) for det in DETS}
NUM["fedshap_default_minus_scpc_by_cell"] = {f"{ds}/{det}": ci(paired(u[(u.detector == det) & (u.dataset == ds)], "fedshap_default", P))
                                             for ds in DSETS for det in DETS if ((u.dataset == ds) & (u.method == P)).any()}
# fraction of the FedLENS-lite -> Fed-SHAP(default) gap closed by SCPC, pooled type-weighted
gap = {}
for det in DETS:
    g = u[u.detector == det].groupby("method")["cos"].mean()
    if {"fedshap_default", "fedlens_lite", P} <= set(g.index):
        gap[det] = float((g[P] - g["fedlens_lite"]) / (g["fedshap_default"] - g["fedlens_lite"]))
NUM["gap_closed_fraction"] = gap
NUM["replication_h_minus_x"] = contrast(u, "fedlens_h", "fedlens_x")

# Table: secondary metrics (pooled means)
sec = {}
for met in METRICS[1:]:
    um = unit_table(long, metric=met)
    sec[met] = um[um.method.isin(["fedlens_h", P, "fedshap_default", "reference"])].groupby(["method", "detector"])[met].mean().unstack()
pd.concat(sec, axis=1).round(3).to_csv(OUT / "tables" / "table_secondary_metrics.csv")

# Table: ablations and compute-matched controls
abl = [("A-optimal vs random design (prior b)", f"scpc_tau_b_m{m_lock}", f"scpc_tau_b_rand_m{m_lock}"),
       ("learned vs isotropic covariance (prior b)", f"scpc_tau_b_m{m_lock}", f"scpc_tau_b_iso_m{m_lock}"),
       ("few-shot vs generic covariance (SCPC-0)", P, f"scpc0_m{m_lock}"),
       ("SCPC-0 vs unadapted explainer", f"scpc0_m{m_lock}", "zero_shot"),
       ("prior a vs prior b", f"scpc_tau_a_m{m_lock}", f"scpc_tau_b_m{m_lock}"),
       ("vs probes only (paired LS)", P, f"paired_ls_m{m_lock}"),
       ("vs scalar combination with explainer", P, f"scalar_combo_m{m_lock}"),
       ("vs kernel correction in probe space", P, f"krr_gamma_m{m_lock}")]
rows = []
for lab, A, B in abl:
    for det, v in contrast(u, A, B).items():
        rows.append({"contrast": lab, "A": A, "B": B, "detector": det, **v})
pd.DataFrame(rows).to_csv(OUT / "tables" / "table_ablations.csv", index=False)
NUM["ablation_means"] = u[u.method.str.contains(f"_m{m_lock}$")].groupby(["method", "detector"])["cos"].mean().unstack().round(4).to_dict()

# Table: mechanism diagnostics, end-to-end
diagnostics_table(runs, OUT / "tables")
e2e = []
for r in runs:
    e = r.get("end_to_end")
    if not e:
        continue
    for pol, v in e["policies"].items():
        e2e.append({"dataset": r["dataset"], "seed": r["seed"], "detector": r["detector"], "policy": pol,
                    **{k: v.get(k) for k in ["all", "known", "new"]}})
    for k in ["novelty_auroc", "known_misrouted_frac", "new_correct_frac"]:
        NUM.setdefault("e2e_routing", {}).setdefault(k, []).append({"dataset": r["dataset"], "seed": r["seed"],
                                                                    "detector": r["detector"], "value": e.get(k)})
if e2e:
    E = pd.DataFrame(e2e)
    E.groupby(["detector", "policy"])[["all", "known", "new"]].mean().round(3).to_csv(OUT / "tables" / "table_end_to_end.csv")
for k, lst in NUM.get("e2e_routing", {}).items():
    df = pd.DataFrame(lst).dropna()
    NUM["e2e_routing"][k] = {"min": float(df.value.min()), "max": float(df.value.max()),
                             "mean_by_detector": df.groupby("detector").value.mean().to_dict()} if len(df) else None

# ------------------------------------------------------------------ figures (manuscript Figs. 1 and 2)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, GRAY, VIOLET = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#6a4ce2"
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.edgecolor": "#bbbbbb"})
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
meths = [(P, f"SCPC (m={m_lock})", BLUE, "-o"), ("fedlens_h", "FedLENS-h", ORANGE, "-s"),
         ("fedlens_lite", "FedLENS-lite", VIOLET, "-^"), ("finetune", "Fine-tuning", AQUA, "-d"), ("zero_shot", "Unadapted", GRAY, "--")]
for ax, det in zip(axes, DETS):
    for m, lab, c, st in meths:
        ys = [unit_table(long, K=K).query("method==@m and detector==@det").cos.mean() for K in (1, 5, 10)]
        ax.plot([1, 5, 10], ys, st, color=c, lw=1.5, ms=3.5, label=lab, mec="white", mew=0.6)
    ax.set_xticks([1, 5, 10]); ax.set_xlabel("labeled windows K"); ax.set_title(f"{det.capitalize()} detector", fontsize=7, loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("cosine with reference")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.55, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(OUT / "figures" / "fig_k.pdf"); fig.savefig(OUT / "figures" / "fig_k.png", dpi=200)
plt.close(fig)

D = {r["dataset"]: r["split"]["n_features_used"] for r in runs}; nb = 12
M = u.groupby(["dataset", "detector", "method"]).cos.mean()
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.1), sharey=True)
pref = P.rsplit("_m", 1)[0]
for ax, ds in zip(axes, DSETS):
    if ds not in D:
        continue
    for det, ls in [("direct", "-"), ("distilled", ":")]:
        ms_ = [m for m in (2, 4, 8, 16) if (ds, det, f"{pref}_m{m}") in M]
        ax.plot([1 + 2 * m * nb for m in ms_], [M[(ds, det, f"{pref}_m{m}")] for m in ms_], ls, marker="o", color=BLUE, lw=1.5, ms=3, label=f"SCPC, {det}")
        fb = [b for b in [8, 16, 32, 64, 128, 256, 512, "default"] if (ds, det, f"fedshap_{b}") in M]
        ax.plot([(2 * D[ds] + 2048 if b == "default" else b) * nb for b in fb], [M[(ds, det, f"fedshap_{b}")] for b in fb],
                ls, marker="s", color=VIOLET, lw=1.2, ms=2.5, label=f"Fed-SHAP, {det}")
        ax.plot(1, M[(ds, det, "fedlens_lite")], "^", color=ORANGE, ms=4, label="FedLENS-lite" if det == "direct" else None)
        ax.plot(1, M[(ds, det, "zero_shot")], "x", color=GRAY, ms=4, label="Unadapted" if det == "direct" else None)
    ax.set_xscale("log"); ax.set_title(NAMES[ds], fontsize=7, loc="left"); ax.set_xlabel("detector evaluations per alert")
    ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_ylim(0.0, 1.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("cosine with reference")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(OUT / "figures" / "fig_frontier.pdf"); fig.savefig(OUT / "figures" / "fig_frontier.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ lock sensitivity
frames = [load_long(root, "dev")[0] for root in [a.registered] + ([a.sensitivity] if a.sensitivity else [])]
frames = [f for f in frames if not f.empty]
if frames:
    ld = pd.concat(frames, ignore_index=True).drop_duplicates(["dataset", "seed", "detector", "type", "rep", "K", "method"])
    NUM["lock_sensitivity"] = decide_lock(ld)
    NUM["lock_sensitivity"]["datasets"] = sorted(ld.dataset.unique())
    m8 = P.replace(f"_m{m_lock}", "_m8")
    NUM["lock_sensitivity"]["confirm_m8_vs_lite"] = contrast(u, m8, "fedlens_lite")
    NUM["lock_sensitivity"]["confirm_m8_vs_h"] = contrast(u, m8, "fedlens_h")
    NUM["lock_sensitivity"]["all_candidates_vs_lite"] = {c: contrast(u, c, "fedlens_lite") for c in
                                                         ["scpc_tau_a_m4", "scpc_tau_b_m4", "scpc_tau_a_m8", "scpc_tau_b_m8"]}
    NUM["lock_sensitivity"]["all_candidates_vs_h"] = {c: contrast(u, c, "fedlens_h", shift=DELTA_NI) for c in
                                                      ["scpc_tau_a_m4", "scpc_tau_b_m4", "scpc_tau_a_m8", "scpc_tau_b_m8"]}

# ------------------------------------------------------------------ 10-epoch detector (Edge-IIoTset)
if a.epochs10:
    l10, r10 = load_long(a.epochs10, "confirm")
    if not l10.empty:
        u10 = unit_table(l10)
        ds10 = sorted(u10.dataset.unique())
        u2 = u[u.dataset.isin(ds10)]
        NUM["epochs10"] = {"datasets": ds10,
                           "balanced_acc_2ep": {det: float(np.mean([r["detector_metrics"]["balanced_acc_test"] for r in runs if r["detector"] == det and r["dataset"] in ds10])) for det in DETS},
                           "balanced_acc_10ep": {det: float(np.mean([r["detector_metrics"]["balanced_acc_test"] for r in r10 if r["detector"] == det])) for det in DETS},
                           "scpc_minus_h_2ep": contrast(u2, P, "fedlens_h"), "scpc_minus_h_10ep": contrast(u10, P, "fedlens_h"),
                           "h_minus_x_2ep": contrast(u2, "fedlens_h", "fedlens_x"), "h_minus_x_10ep": contrast(u10, "fedlens_h", "fedlens_x"),
                           "means_2ep": u2.groupby(["method", "detector"]).cos.mean().unstack().round(3).to_dict(),
                           "means_10ep": u10.groupby(["method", "detector"]).cos.mean().unstack().round(3).to_dict()}

# ------------------------------------------------------------------ revision run (head-to-head, Fed-SHAP B, controls, ...)
if a.revision:
    lr, rr = load_long(a.revision, "confirm")
    if not lr.empty:
        Dk = {(r["dataset"], r["seed"], r["detector"]): r["split"]["n_features_used"] for r in rr}

        def pool(row):
            m = row["method"]
            if m.startswith("h2h_") and "_b" in m:
                base, b = m.rsplit("_b", 1)
                if b.isdigit() and int(b) == Dk[(row["dataset"], row["seed"], row["detector"])] + 2:
                    return f"{base}_bD+2"
            return m
        lr["method"] = lr.apply(pool, axis=1)
        ur = unit_table(lr)
        h2h = sorted(m for m in ur.method.unique() if m.startswith("h2h_"))
        ur[ur.method.isin(h2h + [P])].groupby(["dataset", "detector", "method"]).cos.mean().unstack(["dataset", "detector"]).round(3)\
            .to_csv(OUT / "tables" / "table_h2h_by_dataset.csv")
        rows = []
        for ds in sorted(ur.dataset.unique()):
            for B in h2h:
                for det, v in contrast(ur[ur.dataset == ds], P, B).items():
                    rows.append({"dataset": ds, "baseline": B, "detector": det, **v})
        pd.DataFrame(rows).to_csv(OUT / "tables" / "table_h2h_contrasts.csv", index=False)
        tms = {}
        for r in rr:
            D_ = r["split"]["n_features_used"]
            for e in r["episodes"]:
                for k, v in (e.get("h2h_ms_per_alert") or {}).items():
                    b, bb = k.rsplit("_b", 1)
                    tms.setdefault((r["dataset"], f"{b}_bD+2" if bb.isdigit() and int(bb) == D_ + 2 else k), []).append(v)
        pd.DataFrame([{"dataset": k[0], "method": k[1], "median_ms": float(np.median(v)), "n": len(v)} for k, v in tms.items()])\
            .to_csv(OUT / "tables" / "table_h2h_times.csv", index=False)
        fsB = sorted(m for m in ur.method.unique() if m.startswith("fedshap_"))
        ur[ur.method.isin(fsB + [P])].groupby(["method", "dataset", "detector"]).cos.mean().unstack(["dataset", "detector"]).round(3)\
            .to_csv(OUT / "tables" / "table_fedshap_same_background.csv")
        NUM["revision_scpc_minus_fedshapB"] = {B: contrast(ur, P, B) for B in fsB if "bgB" in B}
        gapB = {}
        for det in DETS:
            g = ur[ur.detector == det].groupby("method")["cos"].mean()
            if {"fedshap_bgB_default", "fedlens_lite", P} <= set(g.index):
                gapB[det] = {"fedlens_lite": float(g["fedlens_lite"]), "scpc": float(g[P]), "fedshap_bgB_default": float(g["fedshap_bgB_default"]),
                             "fraction_closed": float((g[P] - g["fedlens_lite"]) / (g["fedshap_bgB_default"] - g["fedlens_lite"]))}
        NUM["revision_gap_closed_vs_fedshapB"] = gapB
        NUM["revision_compute_matched"] = {B: contrast(ur, P, B) for B in
                                           [f"combo_lite_ls_m{m_lock}", f"scalar_combo_m{m_lock}", f"krr_gamma_m{m_lock}"] if B in set(ur.method)}
        NUM["revision_vs_registered_scpc_mean"] = {"registered": u[u.method == P].groupby("detector").cos.mean().to_dict(),
                                                   "revision": ur[ur.method == P].groupby("detector").cos.mean().to_dict()}
        # P4 on misrouted known alerts
        rows = []
        for r in rr:
            e = r.get("end_to_end") or {}
            pol = e.get("policies", {})
            for k in ["scpc_tau_a_routed", "fedlens_h_routed", "fedlens_lite_routed"]:
                if k in pol and pol[k].get("known_misrouted") is not None:
                    rows.append({"dataset": r["dataset"], "seed": r["seed"], "detector": r["detector"], "type": "run", "policy": k,
                                 "diff": pol[k]["known_misrouted"] - pol["unadapted"]["known_misrouted"],
                                 "n_misrouted": e.get("n_known_misrouted"), "n_known": e.get("n_known")})
        if rows:
            Pm = pd.DataFrame(rows)
            NUM["revision_p4_misrouted"] = {f"{pol}/{det}": {**ci(g), "n_runs": int(len(g)), "n_misrouted_total": int(g.n_misrouted.sum()),
                                                             "n_known_total": int(g.n_known.sum())}
                                            for (pol, det), g in Pm.groupby(["policy", "detector"])}
        G = [dict(e["scpc_guarantee"], dataset=r["dataset"], detector=r["detector"]) for r in rr for e in r["episodes"] if e.get("scpc_guarantee")]
        if G:
            Gd = pd.DataFrame(G)
            Gd.groupby(["dataset", "detector"]).mean(numeric_only=True).round(4).to_csv(OUT / "tables" / "table_guarantees.csv")
            NUM["revision_guarantees_pooled"] = Gd.mean(numeric_only=True).to_dict()
        from fedscpc.utils import load_config
        sz = []
        for r in rr:
            cfg = load_config(r["dataset"], Path(__file__).resolve().parents[1] / "configs")
            Df, C = int(r["split"]["n_features_used"]), len(r["split"]["categories"])
            npar = lambda s: int(sum(x * y + y for x, y in zip(s[:-1], s[1:])))
            sz.append({"dataset": r["dataset"], "D": Df, "C": C,
                       "detector_params": npar([Df] + list(cfg["detector"]["hidden"]) + [C]),
                       "explainer_params": npar([Df + C] + list(cfg["explainer"]["hidden"]) + [Df]),
                       "background_floats": int(cfg["background"]["n_points"]) * Df, "scpc_state_floats_m4": (m_lock + 1) * Df})
        S = pd.DataFrame(sz).groupby("dataset").max()
        S["detector_MB_f32"] = S.detector_params * 4 / 1e6; S["explainer_MB_f32"] = S.explainer_params * 4 / 1e6
        S.round(4).to_csv(OUT / "tables" / "table_model_sizes.csv")

if a.scaling:
    ls_, rs_ = load_long(a.scaling, "confirm")
    if not ls_.empty:
        us = unit_table(ls_)
        NUM["scaling"] = {"n_clients": sorted({r["split"]["n_clients"] for r in rs_}),
                          "balanced_acc": {det: float(np.mean([r["detector_metrics"]["balanced_acc_test"] for r in rs_ if r["detector"] == det])) for det in DETS},
                          "scpc_minus_h": contrast(us, P, "fedlens_h"), "scpc_minus_lite": contrast(us, P, "fedlens_lite")}
if a.alert_rate:
    NUM["alert_rate"] = json.load(open(a.alert_rate))

json.dump(NUM, open(OUT / "paper_numbers.json", "w"), indent=1, default=float)


def fmt(v):
    return f"{v['mean']:+.3f} [{v['ci90_lo']:+.3f}, {v['ci90_hi']:+.3f}]"


L = [f"# Numbers for the manuscript (generated by scripts/make_paper.py)\n", f"Locked method: `{P}`; runs: {len(runs)}\n",
     "## Table: confirmatory tests\n"]
for k, v in res.items():
    L.append(f"- {k}: {fmt(v)}, SCPC better on {100 * v['frac_scpc_better']:.0f}% of units, Holm p = {v['p_holm']:.2g}, supported = {v['supported']}")
for name in ["table_by_dataset", "table_secondary_metrics", "table_ablations", "table_end_to_end", "table_diagnostics",
             "table_h2h_by_dataset", "table_fedshap_same_background", "table_guarantees", "table_model_sizes"]:
    f = OUT / "tables" / f"{name}.csv"
    if f.exists():
        L.append(f"\n## {name}\n\n```\n{pd.read_csv(f).to_string(max_rows=80)}\n```")
L.append("\n## Other in-text numbers\n\nSee paper_numbers.json (keys: scpc_minus_fedlens_h_by_cell, scpc_minus_fedlens_h_K*, "
         "fedshap_default_minus_scpc_by_cell, gap_closed_fraction, replication_h_minus_x, e2e_routing, timing_server, "
         "lock_sensitivity, epochs10, revision_*, scaling, alert_rate).")
(OUT / "paper_numbers.md").write_text("\n".join(L))
print("\n".join(L[:12]))
print(f"\nAll outputs in {OUT}")
