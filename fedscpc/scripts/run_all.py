"""Run every unit of a stage in parallel worker processes; finished units are skipped (resumable).
    python scripts/run_all.py --stage dev --datasets edge_iiotset ciciomt2024 cic_iiot2025 --jobs 4
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from _common import DETECTORS, ROOT, STAGE_SEEDS, result_path


def work(args):
    ds, seed, det, stage, results, extra = args
    out = result_path(results, stage, ds, seed, det)
    if out.exists():
        return f"skip {out.name} ({ds})"
    log = Path(results) / stage / ds / f"seed{seed}_{det}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [sys.executable, str(ROOT / "scripts" / "run_unit.py"), "--dataset", ds, "--seed", str(seed),
           "--detector", det, "--stage", stage, "--results", results] + extra
    t0 = time.time()
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    return f"{'ok ' if rc == 0 else 'FAIL'} {ds} seed{seed} {det} ({time.time() - t0:.0f}s){'' if rc == 0 else ' see ' + str(log)}"


ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["smoke", "dev", "confirm"], required=True)
ap.add_argument("--datasets", nargs="*", default=[])
ap.add_argument("--seeds", nargs="*", type=int, default=None)
ap.add_argument("--detectors", nargs="*", default=DETECTORS)
ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
ap.add_argument("--results", default=str(ROOT / "results"))
ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="passed to run_unit.py, e.g. --set a=b")
a = ap.parse_args()
if not a.datasets:
    raise SystemExit("No datasets given. In Colab this means no dataset is prepared in data/prepared: run (or "
                     "restore) the preparation cells first.")
missing = [d for d in a.datasets if not (ROOT / "data" / "prepared" / f"{d}.parquet").exists()]
if missing:
    print(f"WARNING: no prepared file for {missing} in data/prepared (units will fail).")
seeds = a.seeds or STAGE_SEEDS[a.stage]
tasks = [(ds, s, d, a.stage, a.results, a.extra) for ds in a.datasets for s in seeds for d in a.detectors]
print(f"{len(tasks)} units, {a.jobs} workers")
n_ok = n_fail = n_skip = 0
with ProcessPoolExecutor(a.jobs) as ex:
    for f in as_completed([ex.submit(work, t) for t in tasks]):
        msg = f.result()
        n_ok += msg.startswith("ok"); n_fail += msg.startswith("FAIL"); n_skip += msg.startswith("skip")
        print(msg, flush=True)
print(f"\nSUMMARY {a.stage}: {n_ok} finished, {n_skip} already done, {n_fail} failed")
if n_fail:
    sys.exit(1)
