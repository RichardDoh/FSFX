"""Per-seed split: new / validation / known types, run roles, and federated client assignment.

The split depends only on (dataset, seed), never on the detector, so the two detectors are compared on
identical splits (paired design, as in FedLENS phase II).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..utils import DATASET_IDS, rng_for


@dataclass
class Split:
    categories: list[str]
    y: np.ndarray                     # category index per row
    new_types: list[str]
    val_types: list[str]
    known_types: list[str]
    role: np.ndarray                  # per row: train | val | test | unseen | new
    client: np.ndarray                # per row client id (train rows), -1 otherwise
    n_clients: int
    info: dict = field(default_factory=dict)


def _pick_types(cands: list[str], n: int, cat_of: dict, protected: dict, rng) -> list[str]:
    """Pick n types without removing the last remaining type of any category."""
    chosen = []
    for t in rng.permutation(cands):
        if len(chosen) == n:
            break
        c = cat_of[t]
        if protected[c] > 1:
            chosen.append(str(t))
            protected[c] -= 1
    return chosen


def make_split(meta: pd.DataFrame, cfg: dict, seed: int) -> Split:
    dcfg, fcfg = cfg["dataset"], cfg["federation"]
    benign = dcfg["benign_category"]
    ds_id = DATASET_IDS.get(dcfg["name"], 0)
    rng = rng_for(ds_id, seed, "split")
    categories = sorted(meta["category"].unique(), key=lambda c: (c != benign, c))
    cat_idx = {c: i for i, c in enumerate(categories)}
    y = meta["category"].map(cat_idx).to_numpy()
    tinfo = meta.groupby("type").agg(category=("category", "first"), n_runs=("run", "nunique"))
    cat_of = tinfo["category"].to_dict()
    eligible = sorted(t for t, r in tinfo.iterrows()
                      if r.category != benign and r.n_runs >= dcfg["min_runs_new_type"])
    protected = tinfo.groupby("category").size().to_dict()
    new = _pick_types(eligible, dcfg["n_new_types"], cat_of, protected, rng)
    val = _pick_types([t for t in eligible if t not in new], dcfg["n_val_types"], cat_of, protected, rng)
    known = sorted(t for t in tinfo.index if t not in new and t not in val)

    role = np.full(len(meta), "train", dtype=object)
    types = meta["type"].to_numpy()
    runs = meta["run"].to_numpy()
    role[np.isin(types, new)] = "new"
    for t in known + val:
        idx = np.where(types == t)[0]
        trs = np.unique(runs[idx])
        trs = trs[rng.permutation(len(trs))]
        n = len(trs)
        if n >= 2:
            n_test = max(1, int(round(dcfg["test_run_fraction"] * n)))
            n_val = int(round(dcfg["val_run_fraction"] * n)) if n - n_test >= 3 else 0
            test_runs, val_runs = set(trs[:n_test]), set(trs[n_test:n_test + n_val])
            role[idx[np.isin(runs[idx], list(test_runs))]] = "test"
            role[idx[np.isin(runs[idx], list(val_runs))]] = "val"
        else:  # single run: time-ordered 75/25 split within the run
            cut = int(0.75 * len(idx))
            role[idx[cut:]] = "test"

    # ---- sites (FedLENS): every row of a known/validation type gets a site, by device or by Dirichlet over runs.
    # The last n_unseen sites never take part in training (their rows get role 'unseen').
    n_clients, n_unseen = fcfg["n_clients"], int(fcfg.get("n_unseen_sites", 0))
    n_sites = n_clients + n_unseen
    site = np.full(len(meta), -1, dtype=int)
    kv = np.where(np.isin(types, known + val))[0]
    devices = meta["device"].to_numpy().astype(str)
    use_device = fcfg["assignment"] == "device" and len(set(devices[kv]) - {""}) >= n_sites
    crng = rng_for(ds_id, seed, "clients")
    if use_device:
        devs = sorted(set(devices[kv]))
        devs = [devs[i] for i in crng.permutation(len(devs))]
        site_of = {d: i % n_sites for i, d in enumerate(devs)}
        site[kv] = [site_of[d] for d in devices[kv]]
        unit = devices
    else:
        alpha = fcfg["dirichlet_alpha"]
        for t in sorted(set(types[kv])):
            ti = kv[types[kv] == t]
            p = crng.dirichlet(alpha * np.ones(n_sites))
            for r in np.unique(runs[ti]):
                site[ti[runs[ti] == r]] = crng.choice(n_sites, p=p)
        unit = np.array([f"{t}|{r}" for t, r in zip(types, runs)], dtype=object)
    train_sites = list(range(n_clients))
    # (FedLENS) every category must be present in training: swap a unit holding a missing category into a
    # training site, in exchange for a training-site unit whose categories are all covered elsewhere.
    cats = meta["category"].to_numpy()
    swaps = 0
    for _ in range(50):
        intr = np.isin(site, train_sites) & (role == "train")
        missing = sorted(set(cats[kv]) - set(cats[intr]))
        if not missing:
            break
        c_ = missing[0]
        cand_out = np.unique(unit[kv][(cats[kv] == c_) & (role[kv] == "train") & ~np.isin(site[kv], train_sites)])
        if len(cand_out) == 0:
            break
        u_out = cand_out[0]
        is_kv = np.zeros(len(meta), bool); is_kv[kv] = True
        s_out = int(site[(unit == u_out) & is_kv][0])
        cand = []
        for u_ in np.unique(unit[kv][np.isin(site[kv], train_sites)]):
            mu = unit == u_
            rest = intr & ~mu
            if set(cats[mu & intr]) <= set(cats[rest]):
                cand.append(u_)
        if not cand:
            break
        u_in = cand[int(crng.integers(len(cand)))]
        s_in = int(site[(unit == u_in) & is_kv][0])
        site[(unit == u_out) & is_kv] = s_in          # only rows of known/validation types carry a site
        site[(unit == u_in) & is_kv] = s_out
        swaps += 1
    unseen_rows = np.isin(site, list(range(n_clients, n_sites)))
    role[unseen_rows & np.isin(role, ["train", "val", "test"])] = "unseen"
    client = np.full(len(meta), -1, dtype=int)
    tr = np.where(role == "train")[0]
    client[tr] = site[tr]
    counts = np.bincount(client[tr], minlength=n_clients)
    small = [k for k in range(n_clients) if 0 < counts[k] < fcfg["min_client_windows"]]
    for k in small:
        client[client == k] = int(np.argmax(counts))
    used = sorted(set(client[tr]))
    remap = {k: i for i, k in enumerate(used)}
    client[tr] = [remap[k] for k in client[tr]]
    info = {"assignment": "device" if use_device else "dirichlet", "n_sites": n_sites, "n_unseen_sites": n_unseen,
            "category_swaps": swaps, "clients_merged": len(small), "client_sizes": np.bincount(client[tr]).tolist(),
            "n_rows": {r: int((role == r).sum()) for r in ["train", "val", "test", "unseen", "new"]}}
    return Split(categories, y, new, val, known, role, client, len(used), info)
