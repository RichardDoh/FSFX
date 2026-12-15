"""Prepare a raw dataset into the standard parquet file used by every experiment."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import file_sha256, save_json
from .adapters import META, load_raw

LOG = logging.getLogger(__name__)


def clean_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict]:
    feats = [c for c in df.columns if c not in META]
    report = {"dropped_non_numeric": [], "dropped_constant": [], "nan_filled": {}}
    num = {}
    for c in feats:
        col = pd.to_numeric(df[c], errors="coerce")
        frac_bad = float(col.isna().mean() - df[c].isna().mean())
        if frac_bad > 0.5:
            report["dropped_non_numeric"].append(c)
            continue
        col = col.replace([np.inf, -np.inf], np.nan).astype(np.float64)
        n_nan = int(col.isna().sum())
        if n_nan:
            report["nan_filled"][c] = n_nan
            col = col.fillna(0.0)
        num[c] = col.values
    X = pd.DataFrame(num)
    const = [c for c in X.columns if np.nanstd(X[c].values) == 0]
    report["dropped_constant"] = const
    X = X.drop(columns=const)
    X.columns = [f"f__{c}" for c in X.columns]
    return X, list(X.columns), report


def subsample(df: pd.DataFrame, max_per_run: int, max_per_type: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    keep = []
    for _, idx in df.groupby("run", sort=True).indices.items():
        if len(idx) > max_per_run:
            idx = np.sort(rng.choice(idx, max_per_run, replace=False))
        keep.append(idx)
    df = df.iloc[np.sort(np.concatenate(keep))]
    keep = []
    for _, idx in df.groupby("type", sort=True).indices.items():
        if len(idx) > max_per_type:
            idx = np.sort(rng.choice(idx, max_per_type, replace=False))
        keep.append(idx)
    return df.iloc[np.sort(np.concatenate(keep))].reset_index(drop=True)


def prepare(cfg: dict, out_path: str | Path | None = None) -> Path:
    out_path = Path(out_path or cfg["dataset"]["prepared_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    LOG.info("Loading raw data with adapter '%s'", cfg["adapter"]["kind"])
    raw = load_raw(cfg)
    n_raw = len(raw)
    raw = subsample(raw, cfg["dataset"]["max_windows_per_run"], cfg["dataset"]["max_windows_per_type"])
    X, feats, report = clean_features(raw)
    out = pd.concat([X.reset_index(drop=True), raw[META].reset_index(drop=True)], axis=1)
    out.to_parquet(out_path, index=False)
    runs_per_type = out.groupby("type")["run"].nunique()
    meta = {
        "dataset": cfg["dataset"]["name"], "adapter": cfg["adapter"], "n_raw_rows": n_raw,
        "n_rows": len(out), "n_features": len(feats), "features": feats,
        "types": out["type"].value_counts().to_dict(),
        "categories": out.groupby("category")["type"].unique().apply(sorted).to_dict(),
        "runs_per_type": runs_per_type.to_dict(),
        "types_with_ge2_runs": int((runs_per_type >= 2).sum()),
        "cleaning": report, "sha256": file_sha256(out_path),
        "subsampling": {"max_windows_per_run": cfg["dataset"]["max_windows_per_run"],
                        "max_windows_per_type": cfg["dataset"]["max_windows_per_type"], "seed": 0},
    }
    save_json(meta, out_path.with_suffix(".meta.json"))
    LOG.info("Prepared %s: %d rows, %d features, %d types (%d with >=2 runs)", out_path, len(out),
             len(feats), out["type"].nunique(), meta["types_with_ge2_runs"])
    return out_path


def load_prepared(path: str | Path) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    df = pd.read_parquet(path)
    feats = [c for c in df.columns if c.startswith("f__")]
    return df[feats].to_numpy(np.float64), df[META].reset_index(drop=True), feats
