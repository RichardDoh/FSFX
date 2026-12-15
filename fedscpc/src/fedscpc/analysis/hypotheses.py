"""Amendment A5: decision rule (development stage) and confirmatory hypotheses P1-P5.

Every rule here is fixed before the confirmatory seeds are run (see PREREGISTRATION_A5.md).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stats import hboot_mean, holm, paired, unit_table, wilcoxon_greater

# simplicity order: fewer probes first, then the prior without a kernel correction (a) before (b)
LOCK_CANDIDATES = [("a", 4), ("b", 4), ("a", 8), ("b", 8)]
LOCK_TOLERANCE = 0.005
DELTA_NI = 0.01


def decide_lock(long_dev: pd.DataFrame) -> dict:
    """Simplest SCPC configuration whose pooled development mean (datasets weighted equally, both
    detectors) is within 0.005 cosine of the best candidate."""
    u = unit_table(long_dev)
    means = {}
    for prior, m in LOCK_CANDIDATES:
        g = u[u.method == f"scpc_tau_{prior}_m{m}"]
        if len(g) == 0:
            continue
        means[(prior, m)] = float(g.groupby("dataset")["cos"].mean().mean())
    if not means:
        raise ValueError("No SCPC results in development data")
    best = max(means.values())
    for cand in LOCK_CANDIDATES:
        if cand in means and means[cand] >= best - LOCK_TOLERANCE:
            prior, m = cand
            break
    return {"locked": {"prior": prior, "m": m, "method": f"scpc_tau_{prior}_m{m}"},
            "dev_means": {f"scpc_tau_{p}_m{mm}": v for (p, mm), v in means.items()},
            "rule": f"simplest of {LOCK_CANDIDATES} within {LOCK_TOLERANCE} of the best pooled dev mean"}


def _test(diff_df: pd.DataFrame, margin: float, kind: str) -> dict | None:
    if diff_df is None or len(diff_df) == 0:
        return None
    est, lo, hi = hboot_mean(diff_df, "diff")
    shift = margin if kind == "noninferiority" else 0.0
    p = wilcoxon_greater(diff_df["diff"].to_numpy(), shift)
    supported = (lo > -margin) if kind == "noninferiority" else (lo > 0)
    return {"kind": kind, "margin": margin if kind == "noninferiority" else 0.0, "mean": est, "ci90": [lo, hi],
            "n_units": int(len(diff_df)), "frac_better": float((diff_df["diff"] > 0).mean()), "p_raw": p,
            "ci_criterion_met": bool(supported)}


def confirmatory(long: pd.DataFrame, runs: list[dict], primary: str, timing: dict | None) -> dict:
    u = unit_table(long)
    tests = {}
    for det, label in [("direct", "P1"), ("distilled", "P2")]:
        d = paired(u[u.detector == det], primary, "fedlens_lite")
        tests[f"{label}_{primary}_gt_fedlens_lite_{det}"] = _test(d, 0.0, "superiority")
    for det in ["direct", "distilled"]:
        d = paired(u[u.detector == det], primary, "fedlens_h")
        tests[f"P3_{primary}_noninferior_fedlens_h_{det}"] = _test(d, DELTA_NI, "noninferiority")
    # P4: end-to-end, known-type alerts, unit = run
    for det in ["direct", "distilled"]:
        rows = []
        for r in runs:
            e = r.get("end_to_end")
            if r["detector"] != det or not e:
                continue
            a = e["policies"].get("scpc_tau_a_routed", {}).get("known")
            b = e["policies"]["unadapted"]["known"]
            if a is not None and b is not None:
                rows.append({"dataset": r["dataset"], "seed": r["seed"], "diff": a - b})
        d = pd.DataFrame(rows)
        if len(d):
            tests[f"P4_scpc_tau_a_routed_known_noninferior_unadapted_{det}"] = _test(d, DELTA_NI, "noninferiority")
    tests = {k: v for k, v in tests.items() if v is not None}
    adj = holm({k: v["p_raw"] for k, v in tests.items()})
    for k in tests:
        tests[k]["p_holm"] = adj[k]
        tests[k]["supported"] = bool(tests[k]["ci_criterion_met"] and adj[k] < 0.05)
    out = {"primary_method": primary, "tests": tests}
    if timing:
        out["P5"] = timing_criterion(timing)
    return out


def timing_criterion(timing: dict) -> dict:
    res = {}
    for host, t in timing.items():
        m4 = t.get("scpc_m4_ms")
        limit = 15.0 if "pi" in host.lower() or "arm" in t.get("machine", "").lower() else 2.0
        res[host] = {"scpc_m4_ms": m4, "limit_ms": limit, "met": (m4 is not None and m4 <= limit)}
    return res


def save(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1, default=float)
