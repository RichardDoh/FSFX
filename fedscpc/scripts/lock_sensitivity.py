"""Sensitivity of the A5 lock: apply the same decision rule to development results from several folders
(e.g. the original dev stage + a re-run of a dataset that failed). Reports only; never writes a lock.
    python scripts/lock_sensitivity.py --dev-dirs RESULTS/dev SENS/dev
"""
import argparse
import json

import pandas as pd

import _common  # noqa: F401  (sets sys.path)
from fedscpc.analysis.hypotheses import decide_lock
from fedscpc.analysis.stats import load_long

ap = argparse.ArgumentParser()
ap.add_argument("--dev-dirs", nargs="+", required=True, help="folders that contain <dataset>/seed100_*.json")
ap.add_argument("--lock", default=None, help="the committed locked_A5.json, to compare with")
a = ap.parse_args()
frames = []
for d in a.dev_dirs:
    long, runs = load_long(d.rstrip("/").rsplit("/", 1)[0], d.rstrip("/").rsplit("/", 1)[1])
    print(f"{d}: {len(runs)} units, datasets {sorted({r['dataset'] for r in runs})}")
    frames.append(long)
long = pd.concat(frames, ignore_index=True).drop_duplicates(["dataset", "seed", "detector", "type", "rep", "K", "method"])
dec = decide_lock(long)
print("\nDatasets used:", sorted(long.dataset.unique()))
print("Pooled development means:", {k: round(v, 4) for k, v in dec["dev_means"].items()})
print("Rule would select:", dec["locked"]["method"])
if a.lock:
    lk = json.load(open(a.lock))["locked"]["method"]
    print("Committed lock:   ", lk, "->", "SAME decision" if lk == dec["locked"]["method"] else "DIFFERENT decision")
