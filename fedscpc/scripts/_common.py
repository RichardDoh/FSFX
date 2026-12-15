"""Shared CLI plumbing: repository paths and config loading."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import os

LOCK_FILE = Path(os.environ.get("FEDSCPC_LOCK", ROOT / "configs" / "locked_A5.json"))
STAGE_SEEDS = {"dev": [100], "confirm": [20, 21, 22, 23, 24], "smoke": [0]}
DETECTORS = ["direct", "distilled"]


def result_path(results_dir, stage, dataset, seed, detector):
    return Path(results_dir) / stage / dataset / f"seed{seed}_{detector}.json"
