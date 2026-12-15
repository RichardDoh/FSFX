"""Confirmatory analysis (A5): hypotheses P1-P5, main/diagnostic/end-to-end tables, frontier figure.
    python scripts/analyse.py --stage confirm
"""
import argparse
import json
from pathlib import Path

from _common import LOCK_FILE, ROOT
from fedscpc.analysis import report
from fedscpc.analysis.hypotheses import confirmatory, save
from fedscpc.analysis.stats import load_long, paired, unit_table, hboot_mean

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="confirm")
ap.add_argument("--results", default=str(ROOT / "results"))
ap.add_argument("--timing", nargs="*", default=None, help="timing JSON files (server, raspberry pi)")
a = ap.parse_args()
out = Path(a.results) / "analysis" / a.stage
out.mkdir(parents=True, exist_ok=True)
long, runs = load_long(a.results, a.stage)
if long.empty:
    raise SystemExit("no results")
long.to_csv(out / "episodes_long.csv.gz", index=False)
lock_file = LOCK_FILE
if lock_file.exists():
    locked = json.load(open(lock_file))["locked"]
else:
    if a.stage == "confirm":
        raise SystemExit("confirmatory analysis requires configs/locked_A5.json")
    ms = sorted(int(m.split("_m")[-1]) for m in long.method.unique() if m.startswith("scpc_tau_b_m"))
    m_ = 8 if 8 in ms else max(ms)
    locked = {"method": f"scpc_tau_b_m{m_}", "m": m_, "prior": "b"}
    print(f"No lock file: DESCRIPTIVE analysis with scpc_tau_b_m{m_} (not a confirmatory test)")
timing = None
if a.timing:
    timing = {Path(f).stem: json.load(open(f)) for f in a.timing}
res = confirmatory(long, runs, locked["method"], timing)
res["stage"] = a.stage
res["n_runs"] = len(runs)
save(res, out / "hypotheses.json")
report.main_table(long, locked["m"], out)
report.diagnostics_table(runs, out)
report.e2e_table(runs, out)
D_by = {r["dataset"]: r["split"]["n_features_used"] for r in runs}
nb = 12
m_grid = sorted({int(m.split("_m")[-1]) for m in long.method.unique() if m.startswith("scpc_tau_b_m")})
report.frontier_figure(long, D_by, nb, out, m_grid)
u = unit_table(long)
print(f"\n== {a.stage}: {len(runs)} runs, {u[['dataset','seed','detector','type']].drop_duplicates().shape[0]} type units")
for k, v in res["tests"].items():
    print(f"{k:62s} mean {v['mean']:+.4f} CI90 [{v['ci90'][0]:+.4f},{v['ci90'][1]:+.4f}] "
          f"n={v['n_units']} p_holm={v['p_holm']:.2g} -> " +
          (('SUPPORTED' if v['supported'] else 'not supported') if a.stage == "confirm"
           else ('criterion met (exploratory)' if v['supported'] else 'criterion not met (exploratory)')))
if "P5" in res:
    print("P5:", res["P5"])
print("Outputs in", out)
