#!/usr/bin/env python3
"""Window and alert rates per gateway from CIC IIoT 2025 timestamps, compared with SCPC serving capacity.

Reviewer request (deployment feasibility without edge hardware): how many 10-s windows - and hence at most
how many alerts - a single device/gateway produces per second, against the measured per-alert serving time.
Every window is treated as a potential alert (an upper bound on the explanation load).

Usage:
  python scripts/alert_rate.py --raw /path/to/ciciot2025 --timing results/timing_server.json --out rate.json
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True, help="folder with attack_samples_10sec.csv and benign_samples_10sec.csv")
ap.add_argument("--timing", default=None, help="timing JSON from timing_edge.py (ms per alert)")
ap.add_argument("--ms", type=float, default=None, help="per-alert serving time in ms if no timing file")
ap.add_argument("--out", default="alert_rate.json")
a = ap.parse_args()

frames = []
for f in sorted(glob.glob(os.path.join(a.raw, "*_samples_10sec.csv"))):
    cols = pd.read_csv(f, nrows=0).columns
    use = [c for c in ["timestamp_start", "device_name"] if c in cols]
    if len(use) < 2:
        raise SystemExit(f"{f}: needs timestamp_start and device_name columns, found {list(cols)[:20]}...")
    d = pd.read_csv(f, usecols=use, low_memory=False)
    d["is_attack"] = "attack" in os.path.basename(f)
    frames.append(d)
if not frames:
    raise SystemExit(f"no *_samples_10sec.csv files in {a.raw}")
df = pd.concat(frames, ignore_index=True)
df["t"] = pd.to_datetime(df["timestamp_start"], utc=True, errors="coerce")
df = df.dropna(subset=["t"])

out = {"n_windows": int(len(df)), "n_devices": int(df["device_name"].nunique())}
for label, sub in [("all_windows", df), ("attack_windows", df[df.is_attack])]:
    per_dev = []
    peak_10s = []
    for dev, g in sub.groupby("device_name"):
        span = (g["t"].max() - g["t"].min()).total_seconds()
        if span > 0:
            per_dev.append(len(g) / span)
        peak_10s.append(g.set_index("t").resample("10s").size().max() / 10.0)
    all_10s = sub.set_index("t").resample("10s").size()
    out[label] = {"mean_rate_per_device_per_s": float(np.mean(per_dev)) if per_dev else None,
                  "max_mean_rate_per_device_per_s": float(np.max(per_dev)) if per_dev else None,
                  "peak_rate_per_device_per_s_10s_bins": float(np.max(peak_10s)) if peak_10s else None,
                  "peak_rate_all_devices_per_s_10s_bins": float(all_10s.max() / 10.0) if len(all_10s) else None}

ms = None
if a.timing and os.path.exists(a.timing):
    t = json.load(open(a.timing))
    ms = {k: v for k, v in t.items() if isinstance(v, (int, float)) and "ms" in k}
elif a.ms:
    ms = {"scpc_ms_per_alert": a.ms}
if ms:
    peak = out["attack_windows"]["peak_rate_all_devices_per_s_10s_bins"] or 0.0
    out["capacity"] = {k: {"alerts_per_s_one_core": 1000.0 / v,
                           "utilisation_at_peak_all_devices": peak * v / 1000.0} for k, v in ms.items() if v > 0}
json.dump(out, open(a.out, "w"), indent=2)
print(json.dumps(out, indent=2))
