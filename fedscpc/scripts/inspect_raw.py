"""Print columns, dtypes and value counts of candidate label columns of a raw file (or first file of a dir).
Use it to fill the *_col fields of configs/datasets/cic_iiot2025.yaml."""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--path", required=True)
ap.add_argument("--glob", default="*.csv")
ap.add_argument("--rows", type=int, default=50000)
a = ap.parse_args()
p = Path(a.path)
if not p.exists():
    raise SystemExit(f"Path not found: {p}\nRun: python scripts/find_datasets.py --root /content/drive/MyDrive")
files = [p] if p.is_file() else sorted(p.rglob(a.glob))
if not files:
    raise SystemExit(f"No files matching '{a.glob}' under {p}. Try --glob '*.parquet', or run scripts/find_datasets.py")
f = files[0]
df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f, nrows=a.rows, low_memory=False)
print(f"File: {f}\nShape (first {a.rows} rows): {df.shape}\n")
for c in df.columns:
    nun = df[c].nunique()
    line = f"{c:45s} {str(df[c].dtype):10s} unique={nun}"
    if df[c].dtype == object and nun <= 80:
        line += "  e.g. " + ", ".join(map(str, df[c].value_counts().index[:8]))
    print(line)
