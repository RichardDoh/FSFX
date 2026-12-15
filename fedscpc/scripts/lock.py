"""Apply the pre-registered decision rule to the development results and write configs/locked_A5.json.
Commit that file (git) BEFORE running the confirmatory stage."""
import argparse
import glob
import json
from pathlib import Path

from _common import LOCK_FILE, ROOT
from fedscpc.analysis.hypotheses import decide_lock
from fedscpc.analysis.stats import load_long
from fedscpc.utils import file_sha256, provenance, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(ROOT / "results"))
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
out = LOCK_FILE
if out.exists() and not a.force:
    raise SystemExit(f"{out} exists; refusing to overwrite a lock (use --force only if no confirmatory run exists)")
long, runs = load_long(a.results, "dev")
if long.empty:
    raise SystemExit(f"No development results found under {a.results}/dev. Run the development stage first and check its SUMMARY line; failed units have a .log next to where their .json would be.")
dec = decide_lock(long)
dec["dev_files"] = {Path(f).name + "@" + Path(f).parent.name: file_sha256(f)
                    for f in sorted(glob.glob(str(Path(a.results) / "dev" / "*" / "*.json")))}
dec["provenance"] = provenance()
save_json(dec, out)
print(json.dumps(dec["locked"], indent=1), "\nWritten", out, "\nNow: git add configs/locked_A5.json && git commit")
