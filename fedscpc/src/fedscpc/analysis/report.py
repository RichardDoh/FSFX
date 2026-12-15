"""Tables (CSV + LaTeX) and figures from the long results table."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .stats import describe, unit_table

MAIN_METHODS = ["zero_shot", "nearest_support", "finetune", "fedlens_x", "fedlens_h", "fedlens_lite",
                "fastshap_pp_ft", "fedshap_64", "fedshap_256", "fedshap_default"]
LABELS = {"zero_shot": "Unadapted explainer", "nearest_support": "Nearest support Shapley",
          "finetune": "Fine-tuning on K", "fedlens_x": "FedLENS-x", "fedlens_h": "FedLENS-h",
          "fedlens_lite": "FedLENS-lite", "fastshap_pp_ft": "FastSHAP++ (fine-tuned)",
          "fedshap_64": "Fed-SHAP, 64 coalitions", "fedshap_256": "Fed-SHAP, 256 coalitions",
          "fedshap_default": "Fed-SHAP, default budget"}


def scpc_methods(primary_m: int) -> list[str]:
    return [f"scpc0_m{primary_m}", f"scpc_tau_a_m{primary_m}", f"scpc_tau_b_m{primary_m}",
            f"paired_ls_m{primary_m}", f"scalar_combo_m{primary_m}", f"krr_gamma_m{primary_m}",
            f"scpc_tau_b_rand_m{primary_m}", f"scpc_tau_b_iso_m{primary_m}"]


def main_table(long: pd.DataFrame, primary_m: int, out_dir: Path) -> pd.DataFrame:
    u = unit_table(long)
    methods = MAIN_METHODS + scpc_methods(primary_m)
    d = describe(u, methods)
    d.to_csv(out_dir / "table_main.csv", index=False)
    piv = d.assign(cell=d.apply(lambda r: f"{r['mean']:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]", axis=1)) \
        .pivot_table(index="method", columns=["dataset", "detector"], values="cell", aggfunc="first")
    piv = piv.reindex([m for m in methods if m in piv.index])
    piv.index = [LABELS.get(m, m.replace("_", "\\_")) for m in piv.index]
    with open(out_dir / "table_main.tex", "w") as fh:
        fh.write(piv.to_latex(escape=False, na_rep="--"))
    return d


def frontier_figure(long: pd.DataFrame, D_by_dataset: dict, nb: int, out_dir: Path, m_grid: list[int]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u = unit_table(long)
    means = u.groupby(["dataset", "detector", "method"])["cos"].mean()
    dsets = sorted(u.dataset.unique())
    fig, axes = plt.subplots(len(dsets), 2, figsize=(7.2, 2.6 * len(dsets)), squeeze=False, sharey="row")
    for i, ds in enumerate(dsets):
        D = D_by_dataset[ds]
        for j, det in enumerate(["direct", "distilled"]):
            ax = axes[i, j]
            if (ds, det, "zero_shot") not in means:
                continue
            for meth, lab in [("zero_shot", "unadapted"), ("fedlens_lite", "FedLENS-lite"), ("fedlens_h", "FedLENS-h")]:
                ax.plot(1, means[(ds, det, meth)], "o", color="#8a8a8a")
                ax.annotate(lab, (1, means[(ds, det, meth)]), xytext=(4, 0), textcoords="offset points", fontsize=6.5)
            for prefix, col, lab in [("scpc_tau_b_m", "#257de0", "SCPC-τ"), ("scpc0_m", "#f47230", "SCPC-0"),
                                     ("paired_ls_m", "#00b894", "probes only")]:
                xs = [1 + 2 * m * nb for m in m_grid if (ds, det, f"{prefix}{m}") in means]
                ys = [means[(ds, det, f"{prefix}{m}")] for m in m_grid if (ds, det, f"{prefix}{m}") in means]
                ax.plot(xs, ys, "-o", color=col, lw=2, ms=4, label=lab)
            fs = [(b, means.get((ds, det, f"fedshap_{b}"))) for b in [8, 16, 32, 64, 128, 256, 512, "default"]]
            fs = [((2 * D + 2048 if b == "default" else b) * nb, v) for b, v in fs if v is not None]
            if fs:
                ax.plot(*zip(*fs), "-s", color="#6a4ce2", lw=1.5, ms=3, label="Fed-SHAP")
            ax.set_xscale("log"); ax.set_title(f"{ds} — {det}", fontsize=8, loc="left")
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if j == 0:
                ax.set_ylabel("cosine with reference")
            if i == len(dsets) - 1:
                ax.set_xlabel("detector evaluations per alert")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_dir / "fig_frontier.pdf"); fig.savefig(out_dir / "fig_frontier.png", dpi=200)
    plt.close(fig)


def diagnostics_table(runs: list[dict], out_dir: Path) -> pd.DataFrame:
    """Detector quality and mechanism diagnostics (M1-M5), mean over seeds."""
    df = pd.DataFrame([{"dataset": r["dataset"], "seed": r["seed"], "detector": r["detector"],
                        **{f"det_{k}": v for k, v in r.get("detector_metrics", {}).items()
                           if isinstance(v, (int, float)) or v is None},
                        **{f"val_{k}": v for k, v in r.get("validation", {}).items()},
                        **(r.get("diagnostics") or {})} for r in runs])
    agg = df.drop(columns=["seed"]).groupby(["dataset", "detector"]).mean(numeric_only=True)
    agg.to_csv(out_dir / "table_diagnostics.csv")
    return agg


def e2e_table(runs: list[dict], out_dir: Path) -> pd.DataFrame:
    rows = []
    for r in runs:
        e = r.get("end_to_end")
        if not e:
            continue
        for pol, v in e["policies"].items():
            rows.append({"dataset": r["dataset"], "seed": r["seed"], "detector": r["detector"], "policy": pol, **v})
    df = pd.DataFrame(rows)
    if len(df):
        agg = df.groupby(["dataset", "detector", "policy"])[["all", "known", "new"]].mean()
        agg.to_csv(out_dir / "table_end_to_end.csv")
        return agg
    return df
