"""Locate the raw dataset files on Google Drive (or any folder) and print the paths to use in the notebook.
    python scripts/find_datasets.py --root /content/drive/MyDrive
"""
import argparse
import os
import re
from collections import defaultdict

PATTERNS = {
    "edge_iiotset": re.compile(r"edge.?iiot", re.I),
    "ciciomt2024": re.compile(r"ciciomt|iomt.?2024|wifi.?and.?mqtt|\.pcap\.csv$", re.I),
    "cic_iiot2025": re.compile(r"iiot.?2025|datasense|ciciiot", re.I),
}
EXT = (".csv", ".parquet", ".zip", ".gz")

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/content/drive/MyDrive")
ap.add_argument("--max_depth", type=int, default=7)
a = ap.parse_args()
if not os.path.isdir(a.root):
    raise SystemExit(f"{a.root} does not exist (is Drive mounted?)")
hits = defaultdict(list)
data_dirs = defaultdict(lambda: [0, 0])
base = a.root.rstrip("/").count("/")
for d, subdirs, files in os.walk(a.root):
    if d.count("/") - base >= a.max_depth:
        subdirs[:] = []
    for f in files:
        if not f.lower().endswith(EXT):
            continue
        p = os.path.join(d, f)
        try:
            size = os.path.getsize(p)
        except OSError:
            continue
        data_dirs[d][0] += 1; data_dirs[d][1] += size
        for ds, pat in PATTERNS.items():
            if pat.search(p):
                hits[ds].append((p, size))
print("Folders containing data files (csv/parquet/zip):")
for d, (n, s) in sorted(data_dirs.items()):
    print(f"  {n:5d} files {s / 1e6:10.1f} MB  {d}")
for ds in PATTERNS:
    print(f"\nCandidates for {ds}:")
    for p, s in sorted(hits[ds])[:25]:
        print(f"  {s / 1e6:10.1f} MB  {p}")
    if not hits[ds]:
        print("  (none found by name; look at the folder list above)")
print("\nUse a FILE for edge_iiotset (the ML CSV) and a FOLDER for ciciomt2024 and cic_iiot2025."
      "\nZip archives must be extracted first (e.g. !unzip -q <zip> -d <folder>).")
