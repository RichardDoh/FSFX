"""The FedLENS-faithful loaders on mock files that reproduce each dataset's on-disk format."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fedscpc.data.adapters import load_raw
from fedscpc.data.prepare import prepare
from fedscpc.data.splits import make_split
from fedscpc.experiment import Unit
from fedscpc.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)


def mock_cic(d: Path):
    rows = []
    cats = {"ddos": ["ddos_a", "ddos_b", "ddos_c"], "recon": ["recon_a", "recon_b", "recon_c"],
            "web": ["web_a", "web_b"], "brute": ["brute_a", "brute_b", "brute_c"]}
    devs = [f"dev{i}" for i in range(14)]
    for c, ts in cats.items():
        mu_c = rng.normal(0, 2, 6)
        for t in ts:
            mu = mu_c + rng.normal(0, 1, 6)
            for r in range(4):
                dev = devs[0] if c == "web" else devs[rng.integers(len(devs))]   # web attacks from one device
                for _ in range(15):
                    rows.append({"device_name": dev, "device_mac": "aa", "label_full": f"{t}_run{r}", "label1": "attack",
                                 "label2": c, "label3": c, "label4": t, "timestamp": 0, "timestamp_start": "2025-01-01",
                                 "timestamp_end": "2025-01-01", **{f"f{j}": v for j, v in enumerate(np.exp(mu + rng.normal(0, .5, 6)))}})
    pd.DataFrame(rows).to_csv(d / "attack_samples_10sec.csv", index=False)
    rows = []
    t0 = pd.Timestamp("2025-01-01", tz="UTC")
    for i in range(400):
        rows.append({"device_name": devs[i % len(devs)], "device_mac": "aa", "label_full": "benign", "label1": "Benign",
                     "label2": "benign", "label3": "benign", "label4": "benign", "timestamp": 0,
                     "timestamp_start": str(t0 + pd.Timedelta(seconds=10 * i)), "timestamp_end": "x",
                     **{f"f{j}": v for j, v in enumerate(np.exp(rng.normal(0, .5, 6)))}})
    pd.DataFrame(rows).to_csv(d / "benign_samples_10sec.csv", index=False)


def mock_ciciomt(d: Path):
    files = []
    spec = [("Benign", "BENIGN", 1), ("ARP Spoofing", "SPOOFING", 1), ("DDoS ICMP", "DDOS", 2), ("DDoS UDP", "DDOS", 2),
            ("DoS SYN", "DOS", 2), ("DoS TCP", "DOS", 1), ("Recon Ping Sweep", "RECON", 1), ("Recon OS Scan", "RECON", 1),
            ("MQTT Malformed", "MQTT", 1), ("MQTT DoS Connect", "MQTT", 1)]
    for att, cat, nfile in spec:
        mu = rng.normal(0, 2, 5)
        for k in range(nfile):
            name = f"{att.replace(' ', '_')}{k + 1 if nfile > 1 else ''}_train.pcap.csv"
            pd.DataFrame(np.exp(mu + rng.normal(0, .5, (650, 5))), columns=[f"c{j}" for j in range(5)]).to_csv(d / name, index=False)
            files.append({"File": name, "Attack": att, "Category": cat})
        files.append({"File": f"{att.replace(' ', '_')}_test.pcap.csv", "Attack": att, "Category": cat})
    pd.DataFrame(files).to_csv(d / "file_list.csv", index=False, encoding="utf-8-sig")


def mock_edge(f: Path):
    types = ["Normal", "DDoS_UDP", "DDoS_ICMP", "DDoS_TCP", "Port_Scanning", "Fingerprinting", "MITM", "XSS",
             "SQL_injection", "Backdoor", "Password", "Ransomware"]
    rows = []
    for t in types:
        mu = rng.normal(0, 2, 4)
        for _ in range(300):
            x = mu + rng.normal(0, .5, 4)
            rows.append({"frame.time": "x", "ip.src_host": "1.1.1.1", "tcp.payload": "zz", "http.request.method": rng.choice(["GET", "0"]),
                         "mqtt.protoname": rng.choice(["MQTT", "0"]), "Attack_label": int(t != "Normal"), "Attack_type": t,
                         **{f"n{j}": float(v) for j, v in enumerate(x)}})
    df = pd.DataFrame(rows).sample(frac=1, random_state=0)
    df = pd.concat([df, df.iloc[:50]])                     # exact duplicates must be removed
    df.to_csv(f, index=False)


@pytest.fixture(scope="module")
def mocks(tmp_path_factory):
    base = tmp_path_factory.mktemp("raw")
    (base / "cic").mkdir(); (base / "iomt").mkdir()
    mock_cic(base / "cic"); mock_ciciomt(base / "iomt"); mock_edge(base / "edge.csv")
    return {"cic_iiot2025": base / "cic", "ciciomt2024": base / "iomt", "edge_iiotset": base / "edge.csv"}


def cfg_for(ds, path, tmp):
    c = load_config(ds, ROOT / "configs", [], [str(ROOT / "configs/profiles/smoke.yaml")])
    c["adapter"]["raw_path"] = str(path)
    c["adapter"]["work_dir"] = str(tmp / "x")
    c["dataset"]["prepared_path"] = str(tmp / f"{ds}.parquet")
    c["dataset"]["n_new_types"] = 3
    c["dataset"]["n_val_types"] = 2
    c["federation"]["n_clients"] = 3
    return c


def test_cic_loader(mocks, tmp_path):
    df = load_raw(cfg_for("cic_iiot2025", mocks["cic_iiot2025"], tmp_path))
    assert set(df["category"]) == {"benign", "ddos", "recon", "web", "brute"}
    b = df[df["type"] == "benign"]
    assert b["run"].nunique() == 400 * 10 // 180 + 1           # 3-minute blocks of a 4000-second capture
    assert df.loc[df["type"] == "ddos_a", "run"].nunique() == 4
    assert (df["device"] != "").all()
    assert not {"label1", "label_full", "device_name", "timestamp_start"} & set(df.columns)


def test_ciciomt_loader_uses_file_list_and_blocks(mocks, tmp_path):
    df = load_raw(cfg_for("ciciomt2024", mocks["ciciomt2024"], tmp_path))
    assert set(df["type"]) == {"benign", "ARP Spoofing", "DDoS ICMP", "DDoS UDP", "DoS SYN", "DoS TCP",
                               "Recon Ping Sweep", "Recon OS Scan", "MQTT Malformed", "MQTT DoS Connect"}
    assert set(df["category"]) == {"benign", "SPOOFING", "DDOS", "DOS", "RECON", "MQTT"}
    assert df.groupby("run").size().eq(200).all()              # runs are 200-window blocks
    assert df.loc[df["type"] == "DDoS ICMP", "run"].nunique() == 6   # 2 files x 3 whole blocks of 200


def test_edge_loader_dedups_onehots_and_maps_categories(mocks, tmp_path):
    df = load_raw(cfg_for("edge_iiotset", mocks["edge_iiotset"], tmp_path))
    assert len(df) == 12 * 300                                 # duplicates removed
    assert any(c.startswith("http.request.method_") for c in df.columns)
    assert dict(zip(df["type"], df["category"]))["Port_Scanning"] == "Scanning"
    assert set(df.loc[df["type"] == "benign", "category"]) == {"benign"}


@pytest.mark.parametrize("ds", ["cic_iiot2025", "ciciomt2024", "edge_iiotset"])
def test_prepare_split_and_unit_on_mock(ds, mocks, tmp_path):
    c = cfg_for(ds, mocks[ds], tmp_path)
    prepare(c)
    from fedscpc.data.prepare import load_prepared
    _, meta, _ = load_prepared(c["dataset"]["prepared_path"])
    sp = make_split(meta, c, 20)
    assert len(sp.new_types) == 3 and "benign" not in sp.new_types
    assert (sp.role == "unseen").any()                          # unseen sites exist
    tr = sp.role == "train"
    assert set(meta.loc[tr, "category"]) == set(meta["category"])   # every category trains somewhere
    out = Unit(c, 20, "distilled").run()
    assert len(out["episodes"]) > 0 and out["split"]["n_rows"]["unseen"] > 0


def test_category_swap_never_assigns_invalid_site(mocks, tmp_path):
    """Regression: the swap used a site read from a new-type row (-1) and crashed CIC IIoT 2025 seed 100."""
    c = cfg_for("cic_iiot2025", mocks["cic_iiot2025"], tmp_path)
    prepare(c)
    from fedscpc.data.prepare import load_prepared
    _, meta, _ = load_prepared(c["dataset"]["prepared_path"])
    swaps = 0
    for seed in range(60):
        sp = make_split(meta, c, seed)
        tr = sp.role == "train"
        assert (sp.client[tr] >= 0).all()
        assert set(meta.loc[tr, "category"]) == set(meta["category"])
        swaps += sp.info["category_swaps"]
    assert swaps > 0          # the swap path was actually exercised
