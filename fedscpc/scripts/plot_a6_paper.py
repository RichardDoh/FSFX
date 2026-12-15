"""Manuscript figure for Study 3 (amendment A6), computed from the A6 result files only.
    python scripts/plot_a6_paper.py --results A6_FOLDER --out OUT_DIR
(a) error vs coalition evaluations per alert: anytime SCPC vs paired KernelSHAP (same coalition stream),
    mean over the six dataset x detector cells; (b) reference-free estimate vs reference-based value of the
    difference in squared error between SCPC and FedLENS-lite, per alert.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _common  # noqa: F401
from fedscpc.analysis.stats import load_long, unit_table

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

long, runs = load_long(a.results, "confirm")
u = unit_table(long[long.method.str.startswith("a6_")])
ep0 = next(e["a6"] for r in runs for e in r["episodes"] if e.get("a6"))
SC = ep0["start_cost_scpc"]
rows = []
for m in sorted(set(u.method)):
    kind, n = m.split("_p")
    cost = SC + 2 * int(n) if kind == "a6_any" else 2 + 2 * int(n)
    g = u[u.method == m].groupby(["dataset", "detector"]).cos.mean()     # cell means
    rows.append({"series": "anytime" if kind == "a6_any" else "ksp", "cost": cost,
                 "err": float((1 - g).mean()), "lo": float((1 - g).min()), "hi": float((1 - g).max())})
curve = pd.DataFrame(rows).sort_values(["series", "cost"]); curve.to_csv(out / "figA6_curve.csv", index=False)

gaps = []
for r in runs:
    for e in r["episodes"]:
        A = e.get("a6")
        if A and "scpc_tau_a_m4__vs__fedlens_lite" in A["gaps"]:
            g = A["gaps"]["scpc_tau_a_m4__vs__fedlens_lite"]
            gaps += list(zip(g["est"], g["true"]))
G = pd.DataFrame(gaps, columns=["est", "true"]); G.to_csv(out / "figA6_gaps.csv", index=False)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6})
C1, C2, GRAY, INK2 = "#257de0", "#f47230", "#8a8a8a", "#555555"
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.35))
for s, col, mk, lab in [("anytime", C1, "o", "Anytime SCPC (SCPC + random paired probes)"),
                        ("ksp", C2, "s", "Paired KernelSHAP from scratch")]:
    d = curve[curve.series == s]
    ax.fill_between(d.cost, d.lo, d.hi, color=col, alpha=0.15, lw=0)
    ax.plot(d.cost, d.err, "-" + mk, color=col, ms=3, lw=1.1, label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Coalition evaluations per alert"); ax.set_ylabel("1 $-$ cosine with reference")
ax.axvline(SC, color=GRAY, lw=0.6, ls=":")
ax.annotate("SCPC, $m{=}4$\n(10 evaluations)", xy=(SC, 0.0878), xytext=(SC * 2.2, 0.16), fontsize=6, color=INK2,
            arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.5))
ax.legend(frameon=False, fontsize=6, loc="lower left"); ax.set_title("(a) Fidelity vs budget", fontsize=7.5)
ax.yaxis.set_minor_formatter(NullFormatter())
lim = float(np.quantile(np.abs(np.r_[G.est, G.true]), 0.995))
bx.scatter(G.true, G.est, s=2, alpha=0.25, color=C1, lw=0, rasterized=True)
bx.plot([-lim, lim], [-lim, lim], color=GRAY, lw=0.7)
bx.axhline(0, color=GRAY, lw=0.4); bx.axvline(0, color=GRAY, lw=0.4)
bx.set_xlim(-lim, lim); bx.set_ylim(-lim, lim)
bx.set_xlabel("Reference-based difference in squared error"); bx.set_ylabel("Reference-free estimate")
rho = np.corrcoef(G.est, G.true)[0, 1]; agree = float((np.sign(G.est) == np.sign(G.true)).mean())
bx.set_title("(b) SCPC vs FedLENS-lite, per alert", fontsize=7.5)
bx.text(0.04, 0.96, f"r = {rho:.3f}\nsign agreement {100*agree:.0f}%\nn = {len(G):,} alerts", transform=bx.transAxes,
        va="top", fontsize=6, color=INK2)
for x in (ax, bx):
    for s in ("top", "right"): x.spines[s].set_visible(False)
    x.tick_params(labelsize=6, colors=INK2)
fig.tight_layout(w_pad=2.0)
fig.savefig(out / "fig_a6.pdf"); fig.savefig(out / "fig_a6.png", dpi=300)
print(curve.round(4).to_string(index=False)); print("gap r", round(rho, 4), "sign agreement", round(agree, 4), "n", len(G))
