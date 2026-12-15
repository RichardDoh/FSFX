"""Raw-dataset adapters.

Every adapter returns a pandas DataFrame in the *standard schema*:
    feature columns  : numeric, any names (prefixed 'f__' by prepare.py)
    'type'           : fine-grained attack type (str); benign traffic is its own type(s)
    'category'       : attack category (str); benign traffic has category cfg.dataset.benign_category
    'run'            : capture-run / session identifier (str); support and query never share a run
    'device'         : device identifier (str, '' if unknown); used for client assignment
"""
from __future__ import annotations

import glob
import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)
META = ["type", "category", "run", "device"]


def _read_any(path: Path, usecols=None) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path, columns=usecols)
    return pd.read_csv(path, usecols=usecols, low_memory=False)


def _files(raw_path: str, pattern: str) -> list[Path]:
    p = Path(raw_path)
    if p.is_file():
        return [p]
    files = sorted(Path(f) for f in glob.glob(str(p / "**" / pattern), recursive=True))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} under {p}")
    return files


def _category_from_rules(name: str, rules: list, default: str | None = None) -> str:
    low = name.lower()
    for prefix, cat in rules:
        if low.startswith(str(prefix).lower()):
            return cat
    if default is None:
        raise ValueError(f"No category rule matches type '{name}'")
    return default


# ----------------------------------------------------------------------------- Edge-IIoTset
def load_edge_iiotset(acfg: dict, benign: str) -> pd.DataFrame:
    df = _read_any(Path(acfg["raw_path"]))
    tcol = acfg["type_col"]
    df = df.drop(columns=[c for c in acfg.get("drop_cols", []) if c in df.columns])
    types = df[tcol].astype(str).str.strip()
    cmap = acfg["category_map"]
    unknown = sorted(set(types) - set(cmap))
    if unknown:
        raise ValueError(f"Types without a category in category_map: {unknown}")
    out = df.drop(columns=[tcol])
    out["type"] = types.values
    out["category"] = types.map(cmap).values
    # pseudo-runs: contiguous blocks per type in file order (documented assumption)
    n_blocks = int(acfg.get("pseudo_runs_per_type", 8))
    run = np.empty(len(out), dtype=object)
    for t, idx in out.groupby("type").indices.items():
        idx = np.sort(idx)
        blocks = np.array_split(idx, min(n_blocks, len(idx)))
        for b, ii in enumerate(blocks):
            run[ii] = f"{t}#block{b}"
    out["run"] = run
    out["device"] = ""
    return out


# ----------------------------------------------------------------------------- CICIoMT2024
def _ciciomt_type(stem: str) -> str:
    s = re.sub(r"(_train|_test)?(\.pcap)?$", "", stem, flags=re.I)
    s = re.sub(r"[_-]?\d+$", "", s)               # trailing capture index (ICMP1 -> ICMP)
    return s


def load_ciciomt2024(acfg: dict, benign: str) -> pd.DataFrame:
    frames = []
    for f in _files(acfg["raw_path"], acfg.get("file_glob", "*.csv")):
        stem = f.name[: -len(".csv")] if f.name.endswith(".csv") else f.stem
        df = _read_any(f)
        t = _ciciomt_type(stem)
        df["type"] = t
        df["category"] = _category_from_rules(t, acfg["category_rules"])
        df["run"] = stem
        df["device"] = ""
        frames.append(df)
        LOG.info("CICIoMT2024: %s -> type %s (%d rows)", f.name, t, len(df))
    out = pd.concat(frames, ignore_index=True)
    out.loc[out["category"] == "benign", "category"] = benign
    return out


# ----------------------------------------------------------------------------- generic
def load_generic(acfg: dict, benign: str) -> pd.DataFrame:
    if not acfg.get("type_col"):
        raise ValueError("adapter.type_col must be set for the generic adapter "
                         "(run scripts/inspect_raw.py to see the columns)")
    frames = []
    for f in _files(acfg["raw_path"], acfg.get("file_glob", "*.csv")):
        df = _read_any(f)
        df["__file"] = f.stem
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop(columns=[c for c in acfg.get("drop_cols", []) if c in df.columns])
    types = df[acfg["type_col"]].astype(str).str.strip()
    benign_vals = set(acfg.get("benign_values", []))
    if acfg.get("category_col"):
        cats = df[acfg["category_col"]].astype(str).str.strip()
    elif acfg.get("category_map"):
        missing = sorted(set(types) - set(acfg["category_map"]))
        if missing:
            raise ValueError(f"Types missing from category_map: {missing}")
        cats = types.map(acfg["category_map"])
    elif acfg.get("category_rules"):
        cats = types.map(lambda t: _category_from_rules(t, acfg["category_rules"]))
    else:
        raise ValueError("Set category_col, category_map or category_rules")
    cats = cats.where(~(types.isin(benign_vals) | cats.isin(benign_vals)), benign)
    run = df[acfg["run_col"]].astype(str) if acfg.get("run_col") else df["__file"].astype(str)
    dev = df[acfg["device_col"]].astype(str) if acfg.get("device_col") else pd.Series([""] * len(df))
    drop = [c for c in [acfg["type_col"], acfg.get("category_col"), acfg.get("run_col"),
                        acfg.get("device_col"), "__file"] if c]
    out = df.drop(columns=[c for c in drop if c in df.columns])
    out["type"] = types.values
    out["category"] = cats.values
    out["run"] = run.values
    out["device"] = dev.values
    return out


# ----------------------------------------------------------------------------- synthetic
def load_synthetic(acfg: dict, benign: str, seed: int = 12345) -> pd.DataFrame:
    """IoT-like synthetic data: categories x types x runs with run offsets and a nonlinear warp."""
    rng = np.random.default_rng(seed)
    D, C = acfg["n_features"], acfg["n_categories"]
    tpc, R, W = acfg["types_per_attack_category"], acfg["runs_per_type"], acfg["windows_per_run"]
    warp = rng.normal(0, 0.6, (D, D))
    rows, meta = [], []
    specs = [(benign, f"benign_{i}", rng.normal(0, 0.5, D), rng.uniform(0.5, 0.9, D)) for i in range(3)]
    for c in range(1, C):
        mu_c = rng.normal(0, 1.2, D)
        for t in range(tpc):
            off = rng.normal(0, 0.3, D)
            sig = rng.choice(D, 4, replace=False)
            off[sig] += rng.normal(0, 1.6, 4)
            specs.append((f"cat{c}", f"cat{c}_type{t}", mu_c + off, rng.uniform(0.35, 0.8, D)))
    dev_names = [f"dev{i}" for i in range(8)]
    for cat, tname, mu, sc in specs:
        for r in range(R):
            Z = mu + rng.normal(0, 0.35, D) + sc * rng.normal(size=(W, D))
            Z = Z + 0.5 * np.tanh(Z @ warp)
            rows.append(Z)
            meta += [(tname, cat, f"{tname}#run{r}", dev_names[rng.integers(8)])] * W
    X = np.vstack(rows)
    out = pd.DataFrame(X, columns=[f"x{j}" for j in range(D)])
    out[META] = pd.DataFrame(meta, columns=META)
    return out




# ============================================================================ FedLENS-faithful loaders
# Ported from the FedLENS code (fsfx-lle: notebooks/cells/c02_data.py and c02b_multidata.py) so that types,
# categories, capture runs, devices and cleaning are defined exactly as in the FedLENS experiments.
# Differences: the per-type caps use a fixed seed (0) so the prepared table is identical for every
# experimental seed; feature scaling/de-duplication happen later, on training clients only.

CIC_EXCL = {"device_name", "device_mac", "label_full", "label1", "label2", "label3", "label4",
            "timestamp", "timestamp_start", "timestamp_end"}


def _find_or_extract(data_dir: str, kind: str, window: str, work_dir: str) -> Path:
    hits = glob.glob(os.path.join(data_dir, "**", f"{kind}_samples_{window}.csv"), recursive=True)
    if hits:
        return Path(hits[0])
    arc = glob.glob(os.path.join(data_dir, "**", f"{kind}_samples_{window}.csv.tar.xz"), recursive=True)
    if not arc:
        raise FileNotFoundError(f"no {kind}_samples_{window}.csv(.tar.xz) under {data_dir}")
    import tarfile
    os.makedirs(work_dir, exist_ok=True)
    with tarfile.open(arc[0], "r:xz") as t:
        t.extractall(work_dir, filter="data")
    return Path(glob.glob(os.path.join(work_dir, "**", f"{kind}_samples_{window}.csv"), recursive=True)[0])


def load_cic_iiot2025(acfg: dict, benign: str) -> pd.DataFrame:
    """CIC IIoT 2025 (DataSense) windows, as FedLENS: type = label4, category = label2, benign from label1;
    run = label_full (attack run); benign (one long capture) split into contiguous time blocks; device = device_name."""
    root, win = acfg["raw_path"], acfg.get("window", "10sec")
    a = pd.read_csv(_find_or_extract(root, "attack", win, acfg.get("work_dir", "/tmp/fedscpc_extract")), low_memory=False)
    b = pd.read_csv(_find_or_extract(root, "benign", win, acfg.get("work_dir", "/tmp/fedscpc_extract")), low_memory=False)
    df = pd.concat([a, b], ignore_index=True)
    num = [c for c in df.columns if c not in CIC_EXCL and pd.api.types.is_numeric_dtype(df[c])]
    is_b = df["label1"].astype(str).str.lower().str.contains("benign").to_numpy()
    typ = df["label4"].astype(str).to_numpy().astype(object); typ[is_b] = benign
    cat = df["label2"].astype(str).to_numpy().astype(object); cat[is_b] = benign
    vc = pd.Series(typ).value_counts()
    ok = np.isin(typ, vc[vc >= int(acfg.get("min_windows_per_type", 30))].index)
    df, typ, cat = df[ok].reset_index(drop=True), typ[ok], cat[ok]
    run = df["label_full"].astype(str).to_numpy().astype(object)
    tb = pd.to_datetime(df.loc[typ == benign, "timestamp_start"], utc=True, errors="coerce")
    blk = ((tb - tb.min()).dt.total_seconds() // (60 * float(acfg.get("benign_block_min", 3)))).fillna(-1).astype(int)
    run[typ == benign] = np.array([f"benign#{k}" for k in blk.to_numpy()], dtype=object)
    out = df[num].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float64)
    out = np.sign(out) * np.log1p(np.abs(out))                     # (FedLENS) signed log transform
    out["type"], out["category"], out["run"] = typ, cat, run
    out["device"] = df["device_name"].astype(str).to_numpy()
    return out


def load_ciciomt2024_fsfx(acfg: dict, benign: str) -> pd.DataFrame:
    """CICIoMT2024 Wi-Fi/MQTT training captures, as FedLENS: types and categories from file_list.csv; a run is a
    contiguous block of `block` windows inside one capture file; at most cap_per_type windows (whole blocks) per type."""
    root = acfg["raw_path"]
    rng = np.random.default_rng(int(acfg.get("sample_seed", 0)))
    block, cap = int(acfg.get("block", 200)), int(acfg.get("cap_per_type", 6000))
    fl_path = glob.glob(os.path.join(root, "**", "file_list.csv"), recursive=True)
    if not fl_path:
        raise FileNotFoundError(f"file_list.csv not found under {root} (FedLENS uses it for types and categories)")
    fl = pd.read_csv(fl_path[0], encoding="utf-8-sig")
    fl = fl[fl.File.astype(str).str.endswith("_train.pcap.csv")]
    by_type: dict = {}
    for _, r in fl.iterrows():
        p = glob.glob(os.path.join(root, "**", glob.escape(str(r.File))), recursive=True)
        if p:
            by_type.setdefault((str(r.Attack).strip(), str(r.Category).strip()), []).append(p[0])
    frames, num = [], None
    for (att, cg), paths in sorted(by_type.items()):
        blocks = []
        for p in paths:
            n = sum(1 for _ in open(p)) - 1
            blocks += [(p, k) for k in range(n // block)]
        order = rng.permutation(len(blocks))
        blocks = [blocks[i] for i in order][: max(3, cap // block)]
        is_b = cg.upper() == "BENIGN"
        for p in sorted({q for q, _ in blocks}):
            mine = sorted(k for q, k in blocks if q == p)
            df = pd.read_csv(p, low_memory=False)
            num = num or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            for k in mine:
                part = df.iloc[k * block:(k + 1) * block][num].astype(np.float64).copy()
                part["type"] = benign if is_b else att
                part["category"] = benign if is_b else cg
                part["run"] = f"{os.path.basename(p)}#{k}"
                frames.append(part)
        LOG.info("CICIoMT2024 %-28s %3d blocks from %d file(s)", att, len(blocks), len(paths))
    out = pd.concat(frames, ignore_index=True)
    feats = [c for c in out.columns if c not in META]
    X = out[feats].replace([np.inf, -np.inf], 0).fillna(0)
    out[feats] = np.sign(X) * np.log1p(np.abs(X))
    out["device"] = ""
    return out


EDGE_CAT_FSFX = {"DDoS_UDP": "DDoS", "DDoS_ICMP": "DDoS", "DDoS_HTTP": "DDoS", "DDoS_TCP": "DDoS",
                 "Port_Scanning": "Scanning", "Vulnerability_scanner": "Scanning", "Fingerprinting": "Scanning",
                 "MITM": "MITM", "SQL_injection": "Injection", "XSS": "Injection", "Uploading": "Injection",
                 "Backdoor": "Malware", "Password": "Malware", "Ransomware": "Malware"}
EDGE_DROP_FSFX = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
                  "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp", "http.request.uri.query",
                  "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg", "Attack_label",
                  "Attack_type"]
EDGE_CATCOLS_FSFX = ["http.request.method", "http.referer", "http.request.version", "dns.qry.name.len",
                     "mqtt.conack.flags", "mqtt.protoname", "mqtt.topic"]


def load_edgeiiot_fsfx(acfg: dict, benign: str) -> pd.DataFrame:
    """Edge-IIoTset ML file, as FedLENS: drop identifiers, one-hot protocol fields, remove exact duplicates, cap per type.
    The file is shuffled and has no capture IDs: runs are random groups of `block` rows (row-level, NOT capture-disjoint)."""
    rng = np.random.default_rng(int(acfg.get("sample_seed", 0)))
    path = acfg["raw_path"]
    if Path(path).is_dir():
        path = glob.glob(os.path.join(path, "**", "ML-EdgeIIoT-dataset.csv"), recursive=True)[0]
    df = pd.read_csv(path, low_memory=False)
    y = df["Attack_type"].astype(str).to_numpy()
    feats = df.drop(columns=[c for c in EDGE_DROP_FSFX if c in df.columns])
    catcols = [c for c in EDGE_CATCOLS_FSFX if c in feats.columns]
    oh = pd.get_dummies(feats[catcols].astype(str), dtype=float)
    rest = feats.drop(columns=catcols).apply(pd.to_numeric, errors="coerce").fillna(0)
    F = pd.concat([rest, oh], axis=1)
    F["__y"] = y
    F = F.drop_duplicates().reset_index(drop=True)
    y = F.pop("__y").to_numpy()
    cap, block = int(acfg.get("cap_per_type", 6000)), int(acfg.get("block", 50))
    idx = np.concatenate([rng.permutation(np.where(y == t)[0])[:cap] for t in np.unique(y)])
    F, y = F.iloc[idx].reset_index(drop=True), y[idx]
    X = F.to_numpy(np.float64)
    out = pd.DataFrame(np.sign(X) * np.log1p(np.abs(X)), columns=[str(c) for c in F.columns])
    typ = np.where(y == "Normal", benign, y)
    out["type"] = typ
    out["category"] = [benign if v == "Normal" else EDGE_CAT_FSFX[v] for v in y]
    out["run"] = [f"r{i // block}_{t}" for i, t in zip(rng.permutation(len(y)), typ)]
    out["device"] = ""
    return out


ADAPTERS = {"edge_iiotset": load_edge_iiotset, "ciciomt2024": load_ciciomt2024,
            "generic": load_generic, "synthetic": load_synthetic,
            "fsfx_cic_iiot2025": load_cic_iiot2025, "fsfx_ciciomt2024": load_ciciomt2024_fsfx,
            "fsfx_edgeiiot": load_edgeiiot_fsfx}


def load_raw(cfg: dict) -> pd.DataFrame:
    acfg = cfg["adapter"]
    kind = acfg["kind"]
    if kind != "synthetic" and not Path(acfg["raw_path"]).exists():
        raise FileNotFoundError(
            f"adapter.raw_path does not exist: {acfg['raw_path']}\n"
            "Find the dataset on Drive with: python scripts/find_datasets.py --root /content/drive/MyDrive\n"
            "then set the path in the notebook's RAW dictionary.")
    if kind not in ADAPTERS:
        raise ValueError(f"Unknown adapter {kind}")
    df = ADAPTERS[kind](acfg, cfg["dataset"]["benign_category"])
    for c in META:
        df[c] = df[c].astype(str)
    return df
