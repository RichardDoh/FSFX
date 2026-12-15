"""Seeding, configuration, provenance and I/O helpers."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import yaml

LOG = logging.getLogger("fedscpc")

DATASET_IDS = {"edge_iiotset": 1, "cic_iiot2025": 2, "ciciomt2024": 3, "synthetic": 9}
DETECTOR_IDS = {"direct": 1, "distilled": 2, "gbdt": 3}


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")


# ----------------------------------------------------------------------------------- seeding
def rng_for(*keys: int | str) -> np.random.Generator:
    """Independent, reproducible generator for a named component.

    Keys are hashed into a SeedSequence entropy so that e.g. the split of (dataset, seed) does not
    depend on the detector, and each component's stream is independent of the others.
    """
    ints = []
    for k in keys:
        if isinstance(k, str):
            ints.append(int(hashlib.sha256(k.encode()).hexdigest()[:8], 16))
        else:
            ints.append(int(k))
    return np.random.default_rng(np.random.SeedSequence(ints))


def torch_seed(*keys: int | str) -> int:
    return int(rng_for(*keys).integers(0, 2**31 - 1))


# ----------------------------------------------------------------------------------- config
def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_override(s: str) -> dict:
    """'a.b.c=3' -> {'a': {'b': {'c': 3}}} (value parsed as YAML)."""
    key, val = s.split("=", 1)
    node: dict = {}
    cur = node
    parts = key.split(".")
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = yaml.safe_load(val)
    return node


def load_config(dataset: str, config_dir: str | Path, overrides: list[str] | None = None,
                extra_files: list[str] | None = None) -> dict:
    config_dir = Path(config_dir)
    cfg = yaml.safe_load(open(config_dir / "default.yaml"))
    ds_file = config_dir / "datasets" / f"{dataset}.yaml"
    if not ds_file.exists():
        raise FileNotFoundError(f"No dataset config {ds_file}")
    cfg = deep_update(cfg, yaml.safe_load(open(ds_file)))
    for f in extra_files or []:
        ext = json.load(open(f)) if f.endswith(".json") else yaml.safe_load(open(f))
        cfg = deep_update(cfg, ext.get("config_overrides", ext))
    for o in overrides or []:
        cfg = deep_update(cfg, parse_override(o))
    cfg["dataset"]["name"] = dataset
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def provenance() -> dict:
    import importlib
    vers = {}
    for m in ["numpy", "scipy", "sklearn", "torch", "pandas"]:
        try:
            vers[m] = importlib.import_module(m).__version__
        except Exception:  # pragma: no cover
            vers[m] = None
    commit = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        pass
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": vers,
            "git_commit": commit, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cpu_count": os.cpu_count()}


# ----------------------------------------------------------------------------------- io
class NumpyEncoder(json.JSONEncoder):
    def default(self, o: Any):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, cls=NumpyEncoder, indent=1)
    os.replace(tmp, path)


@contextmanager
def timer(store: dict, key: str):
    t0 = time.perf_counter()
    yield
    store[key] = store.get(key, 0.0) + time.perf_counter() - t0
