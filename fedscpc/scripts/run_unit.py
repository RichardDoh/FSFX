"""Run one (dataset, seed, detector) unit.  Example:
    python scripts/run_unit.py --dataset edge_iiotset --seed 100 --detector distilled --stage dev
"""
import argparse
import json
from pathlib import Path

from _common import LOCK_FILE, ROOT, result_path
from fedscpc.experiment import run_unit
from fedscpc.utils import file_sha256, load_config, setup_logging

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--detector", choices=["direct", "distilled", "gbdt"], required=True)
ap.add_argument("--stage", choices=["smoke", "dev", "confirm"], required=True)
ap.add_argument("--results", default=str(ROOT / "results"))
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--profile", default=None, help="extra YAML with overrides (e.g. configs/profiles/fast.yaml)")
a = ap.parse_args()
setup_logging()
profile = a.profile
if profile and not Path(profile).exists() and (ROOT / profile).exists():
    profile = str(ROOT / profile)                 # accept repository-relative profile paths from any directory
if profile and not Path(profile).exists():
    raise SystemExit(f"profile not found: {a.profile}")
cfg = load_config(a.dataset, ROOT / "configs", a.set, [profile] if profile else None)
if not str(cfg["dataset"]["prepared_path"]).startswith("/"):
    cfg["dataset"]["prepared_path"] = str(ROOT / cfg["dataset"]["prepared_path"])
locked = None
lock_file = LOCK_FILE
if a.stage == "confirm":
    if not lock_file.exists():
        raise SystemExit("Confirmatory runs require configs/locked_A5.json (run scripts/lock.py after dev).")
    locked = json.load(open(lock_file))["locked"] | {"lock_sha256": file_sha256(lock_file)}
elif lock_file.exists():
    locked = json.load(open(lock_file))["locked"]
run_unit(cfg, a.seed, a.detector, result_path(a.results, a.stage, a.dataset, a.seed, a.detector), locked)
