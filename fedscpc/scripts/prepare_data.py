"""Raw dataset -> data/prepared/<dataset>.parquet (+ .meta.json). Example:
    python scripts/prepare_data.py --dataset edge_iiotset --set adapter.raw_path=/content/drive/MyDrive/FSFX/Edge-IIoTset/ML-EdgeIIoT-dataset.csv
"""
import argparse

from _common import ROOT
from fedscpc.data.prepare import prepare
from fedscpc.utils import load_config, setup_logging

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--set", nargs="*", default=[], help="config overrides key.sub=value")
ap.add_argument("--out", default=None)
a = ap.parse_args()
setup_logging()
cfg = load_config(a.dataset, ROOT / "configs", a.set)
if a.out is None and not str(cfg["dataset"]["prepared_path"]).startswith("/"):
    cfg["dataset"]["prepared_path"] = str(ROOT / cfg["dataset"]["prepared_path"])
try:
    prepare(cfg, a.out)
except (FileNotFoundError, ValueError) as e:
    raise SystemExit(f"\nPREPARATION FAILED for {a.dataset}:\n{e}")
