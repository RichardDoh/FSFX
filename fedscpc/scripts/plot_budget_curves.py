"""Budget-curve figures in the style of ShaplEIG (Rundel et al., ICML 2026), Figs. 1, 3, 5-6.

Reads per-run result files of the fedscpc revision run (which contains every method) and draws
  Fig. A  error vs coalition evaluations per alert, all estimators       (cf. ShaplEIG Fig. 1)
  Fig. B  SCPC vs its ablations over the number of probe pairs m         (cf. ShaplEIG Fig. 3)
  Fig. C  time per alert vs coalition evaluations                        (cf. ShaplEIG Figs. 5-6)
Every plotted value comes from the result files; nothing is simulated.

Usage:  python scripts/plot_budget_curves.py --revision <OUT>/revision --timing <OUT>/results/timing_server.json --out figs
"""
import argparse, glob, json, re, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# categorical slots (validated reference palette, light mode), fixed order
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, INK, INK2 = "#8a8a8a", "#191919", "#666666"
DS_NAME = {"cic_iiot2025": "CIC IIoT 2025", "ciciomt2024": "CICIoMT2024", "edge_iiotset": "Edge-IIoTset"}
DET_NAME = {"direct": "direct detector", "distilled": "distilled detector"}


def load(rev_dir, metric):
    one_minus = metric == "one_minus_cos"
    metric = "cos" if one_minus else metric
    rows = []
    for f in sorted(glob.glob(os.path.join(rev_dir, "confirm", "*", "seed*_*.json"))):
        r = json.load(open(f))
        budgets = {int(m.rsplit("_b", 1)[1]) for e in r["episodes"] for m in e["methods"]
                   if m.startswith("h2h_") and m.rsplit("_b", 1)[1].isdigit()}
        D = max(b for b in budgets if b not in (10, 18)) - 2 if budgets - {10, 18} else None
        for e in r["episodes"]:
            for meth, sc in e["methods"].items():
                if sc.get(metric) is None:
                    continue
                v = float(sc[metric])
                rows.append(dict(dataset=r["dataset"], seed=r["seed"], detector=r["detector"], D=D,
                                 type=e["type"], method=meth, v=1.0 - v if one_minus else v))
    if not rows:
        raise SystemExit(f"No result files under {rev_dir}/confirm/*/ - point --revision at the revision folder.")
    d = pd.DataFrame(rows)
    # one unit = (dataset, seed, detector, new type), averaged over repetitions and K, as in the paper's tables
    return d.groupby(["dataset", "seed", "detector", "type", "method"], as_index=False).agg(v=("v", "mean"), D=("D", "first"))


def evals_of(method, D):
    """Coalition evaluations per alert, counting the empty and full coalitions (paper convention)."""
    m = re.search(r"_m(\d+)$", method)
    if m:                                   # SCPC family: m complementary pairs + empty + full
        return 2 * int(m.group(1)) + 2
    m = re.search(r"_b(\d+)$", method)
    if m:
        return int(m.group(1))
    if method.endswith("_default"):
        return 2 * D + 2048
    m = re.search(r"fedshap(?:_bgB)?_(\d+)$", method)
    return int(m.group(1)) if m else None


def family(method):
    rules = [(r"^scpc_tau_a_m", "SCPC, prior (a) (ours)"), (r"^scpc0_m", "SCPC-0, no labeled windows (ours)"),
             (r"^h2h_shapleig", "ShaplEIG"), (r"^h2h_cv_leverageshap", "LeverageSHAP + explainer (control variate)"),
             (r"^h2h_selective", "Selective-style combination"), (r"^h2h_leverageshap", "LeverageSHAP"),
             (r"^h2h_kernelshap", "KernelSHAP (shapiq), reference background"),
             (r"^fedshap_bgB", "KernelSHAP (fedscpc), reference background"), (r"^h2h_oddshap", "OddSHAP"),
             (r"^fedshap_(\d+|default)$", "Fed-SHAP (own background)")]
    for pat, name in rules:
        if re.search(pat, method):
            return name
    return None


FAM_STYLE = {  # name -> (color, marker, linestyle, z)
    "SCPC, prior (a) (ours)": (C[0], "o", "-", 6), "SCPC-0, no labeled windows (ours)": (C[1], "s", "-", 5),
    "ShaplEIG": (C[2], "D", "-", 5), "LeverageSHAP + explainer (control variate)": (C[3], "^", "-", 4),
    "Selective-style combination": (C[4], "v", "-", 4), "LeverageSHAP": (C[5], "P", "-", 3),
    "KernelSHAP (shapiq), reference background": (C[6], "X", "-", 3),
    "KernelSHAP (fedscpc), reference background": (C[6], "X", "--", 3), "OddSHAP": (C[7], "*", "-", 3),
    "Fed-SHAP (own background)": (GRAY, "o", "--", 2)}


def budget_key(method):
    """Budget label shared across seeds: 'D+2' and 'default' depend on D, which varies by seed."""
    if method.endswith("_default"):
        return "default"
    m = re.search(r"_b(\d+)$", method)
    if m and method.startswith("h2h_") and int(m.group(1)) not in (10, 18):
        return "D+2"
    return method.rsplit("_", 1)[1]


def summarise(u, keep, robust=False):
    u = u[u.method.isin(keep)].copy()
    u["evals"] = [evals_of(m, D) for m, D in zip(u.method, u.D)]
    u["bkey"] = u.method.map(budget_key)
    g = u.groupby(["dataset", "detector", "fam", "bkey", "seed", "type"], as_index=False).agg(v=("v", "mean"), evals=("evals", "mean"))
    if robust:   # median and interquartile range (for rel_l2, where unstable estimators produce extreme values)
        s = g.groupby(["dataset", "detector", "fam", "bkey"]).agg(evals=("evals", "mean"), mean=("v", "median"),
                                                                  lo=("v", lambda x: x.quantile(.25)), hi=("v", lambda x: x.quantile(.75)),
                                                                  count=("v", "size")).reset_index()
    else:        # mean and standard error of the mean over new-type units
        s = g.groupby(["dataset", "detector", "fam", "bkey"]).agg(evals=("evals", "mean"), mean=("v", "mean"),
                                                                  sem=("v", "sem"), count=("v", "size")).reset_index()
        s["lo"], s["hi"] = s["mean"] - s["sem"], s["mean"] + s["sem"]
    return s


def style_ax(ax, metric, logy, xticks=None):
    from matplotlib.ticker import NullFormatter, FuncFormatter, LogLocator
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        lo, hi = ax.get_ylim()
        if hi / lo < 300:   # under ~2.5 decades: label 1-2-5 steps instead of bare powers of ten
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        from matplotlib.ticker import NullLocator
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.tick_params(labelsize=7, colors=INK2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdbdbd")


def grid(s, refs, metric, logy, ylabel, title, fname, families, xlabel="Coalition evaluations per alert", xticks=None):
    dsets = [d for d in DS_NAME if d in set(s.dataset)]
    fig, axes = plt.subplots(len(dsets), 2, figsize=(7.2, 2.15 * len(dsets) + 0.9), squeeze=False)
    for i, ds in enumerate(dsets):
        for j, det in enumerate(["direct", "distilled"]):
            ax = axes[i, j]
            for fam in families:
                q = s[(s.dataset == ds) & (s.detector == det) & (s.fam == fam)].sort_values("evals")
                if q.empty:
                    continue
                col, mk, ls, z = FAM_STYLE.get(fam, (C[(families.index(fam)) % 8], "o", "-", 3))
                lw = 2.2 if "(ours)" in fam else 1.4
                ax.plot(q.evals, q["mean"], ls=ls, color=col, lw=lw, marker=mk, ms=4.5, zorder=z,
                        markeredgecolor="white", markeredgewidth=0.6, label=fam)
                ax.fill_between(q.evals, q["lo"], q["hi"], color=col, alpha=0.18, lw=0, zorder=z - 1)
            for name, (val, ls) in refs.get((ds, det), {}).items():
                ax.axhline(val, color="#a9a9a9", lw=1.1, ls=ls, zorder=1, label=name)
            style_ax(ax, metric, logy, xticks)
            ax.set_title(f"{DS_NAME[ds]}; {DET_NAME[det]}", fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=7, color=INK2)
            if i == len(dsets) - 1:
                ax.set_xlabel(xlabel, fontsize=7, color=INK2)
    h, l = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    order = [l.index(f) for f in families if f in l] + [k for k, x in enumerate(l) if x not in families]
    fig.legend([h[k] for k in order], [l[k] for k in order], loc="lower center", ncol=3, fontsize=6.5, frameon=False)
    fig.suptitle(title, fontsize=9, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0.075 + 0.01 * (len(order) > 6), 1, 0.975))
    for ext in ("pdf", "png"):
        fig.savefig(f"{fname}.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", required=True, help="folder that contains confirm/<dataset>/seed*_*.json")
    ap.add_argument("--timing", default=None, help="results/timing_server.json (optional, for Fig. C)")
    ap.add_argument("--metric", default="one_minus_cos", choices=["one_minus_cos", "rel_l2", "cos"])
    ap.add_argument("--out", default="figs_budget")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logy = a.metric != "cos"
    robust = a.metric == "rel_l2"
    ylab = {"one_minus_cos": "1 − cosine with reference (mean ± SEM)", "rel_l2": "Relative L2 error (median, IQR)",
            "cos": "Cosine with reference (mean ± SEM)"}[a.metric]
    u = load(a.revision, a.metric)
    u["fam"] = u.method.map(family)

    # ---- Fig. A: all estimators vs budget
    famsA = list(FAM_STYLE)
    sA = summarise(u[u.fam.notna()], set(u.method[u.fam.notna()]), robust)
    refs = {}
    for (ds, det), q in u[u.method.isin(["zero_shot", "fedlens_lite"])].groupby(["dataset", "detector"]):
        mm = q.groupby("method").v.median() if robust else q.groupby("method").v.mean()
        refs[(ds, det)] = {"FedLENS-lite (no probes)": (mm.get("fedlens_lite"), ":"),
                           "unadapted explainer": (mm.get("zero_shot"), (0, (1, 3)))}
        refs[(ds, det)] = {k: v for k, v in refs[(ds, det)].items() if v[0] is not None}
    grid(sA, refs, a.metric, logy, ylab,
         "Explanation error on new attack types vs evaluation budget", os.path.join(a.out, "figA_budget_curves"), famsA)
    sA.to_csv(os.path.join(a.out, "figA_data.csv"), index=False)

    # ---- Fig. B: SCPC ablations over m
    abl = {"scpc_tau_a_m": "SCPC, prior (a) (ours)", "scpc_tau_b_m": "SCPC, prior (b)",
           "scpc0_m": "SCPC-0, no labeled windows (ours)", "combo_lite_ls_m": "FedLENS-lite blended with probes",
           "scalar_combo_m": "Scalar combination, explainer + probes", "paired_ls_m": "Probes only (paired least squares)"}
    ub = u.copy()
    ub["fam"] = [next((n for p, n in abl.items() if re.fullmatch(p + r"\d+", m)), None) for m in ub.method]
    for k, n in zip(["SCPC, prior (b)", "FedLENS-lite blended with probes", "Scalar combination, explainer + probes",
                     "Probes only (paired least squares)"], [2, 3, 4, 7]):
        FAM_STYLE[k] = (C[n], "osDP^vX*"[n], "-", 3)
    sB = summarise(ub[ub.fam.notna()], set(ub.method[ub.fam.notna()]), robust)
    grid(sB, refs, a.metric, logy, ylab, "SCPC and controls that use the same probes",
         os.path.join(a.out, "figB_ablations"), list(abl.values()), xlabel="Coalition evaluations per alert (2m + 2; m = 2, 4, 8, 16)",
         xticks=[6, 10, 18, 34])
    sB.to_csv(os.path.join(a.out, "figB_data.csv"), index=False)

    # ---- Fig. C: time per alert vs budget (medians recorded inside the runs; SCPC from the stand-alone benchmark)
    trow = []
    for f in sorted(glob.glob(os.path.join(a.revision, "confirm", "*", "seed*_*.json"))):
        r = json.load(open(f))
        for e in r["episodes"]:
            for k, v in (e.get("h2h_ms_per_alert") or {}).items():
                trow.append(dict(dataset=r["dataset"], method=k, ms=v, fam=family(k)))
    if trow:
        T = pd.DataFrame(trow)
        T["evals"] = [int(m.rsplit("_b", 1)[1]) for m in T.method]
        T["bkey"] = T.method.map(budget_key)
        T = T.groupby(["dataset", "fam", "bkey"]).agg(evals=("evals", "mean"), ms=("ms", "median"), n=("ms", "size")).reset_index()
        dsets = [d for d in DS_NAME if d in set(T.dataset)]
        fig, axes = plt.subplots(1, len(dsets), figsize=(7.2, 2.6), squeeze=False)
        tim = json.load(open(a.timing)) if a.timing and os.path.exists(a.timing) else None
        for ax, ds in zip(axes[0], dsets):
            for fam in famsA:
                q = T[(T.dataset == ds) & (T.fam == fam)].sort_values("evals")
                if q.empty:
                    continue
                col, mk, ls, z = FAM_STYLE[fam]
                ax.plot(q.evals, q.ms, color=col, marker=mk, ms=4.5, lw=1.4, ls=ls, label=fam,
                        markeredgecolor="white", markeredgewidth=0.6, zorder=z)
            if tim:
                ms = [(2 * m + 2, tim.get(f"scpc_m{m}_ms")) for m in (2, 4, 8, 16) if tim.get(f"scpc_m{m}_ms")]
                ax.plot([x for x, _ in ms], [y for _, y in ms], color=C[0], marker="o", ms=4.5, lw=2.2, zorder=6,
                        markeredgecolor="white", markeredgewidth=0.6, label=f"SCPC (stand-alone benchmark, D={tim.get('D')})")
            ax.set_yscale("log"); style_ax(ax, "", True, [6, 10, 20, 50])
            ax.set_title(DS_NAME[ds], fontsize=8, color=INK)
            ax.set_xlabel("Coalition evaluations per alert", fontsize=7, color=INK2)
        axes[0, 0].set_ylabel("Median time per alert (ms)", fontsize=7, color=INK2)
        h, l = [], []
        for ax in axes.flat:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in l:
                    h.append(hh); l.append(ll)
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, frameon=False)
        fig.suptitle("Cost per alert (shapiq estimators timed inside the runs; SCPC on a separate benchmark)",
                     fontsize=8.5, color=INK, y=0.99)
        fig.tight_layout(rect=(0, 0.2, 1, 0.95))
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(a.out, f"figC_time.{ext}"), dpi=200)
        plt.close(fig)
        T.to_csv(os.path.join(a.out, "figC_data.csv"), index=False)
    print("written:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
