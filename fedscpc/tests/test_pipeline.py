"""End-to-end smoke test on synthetic data: completeness, ranges, split invariance, determinism."""
from pathlib import Path

import numpy as np
import pytest

from fedscpc.data.prepare import load_prepared, prepare
from fedscpc.data.splits import make_split
from fedscpc.experiment import Unit
from fedscpc.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    c = load_config("synthetic", ROOT / "configs", [], [str(ROOT / "configs/profiles/smoke.yaml")])
    c["dataset"]["prepared_path"] = str(tmp_path_factory.mktemp("d") / "synthetic.parquet")
    prepare(c)
    return c


def test_split_independent_of_detector_and_disjoint(cfg):
    _, meta, _ = load_prepared(cfg["dataset"]["prepared_path"])
    s1, s2 = make_split(meta, cfg, 3), make_split(meta, cfg, 3)
    assert s1.new_types == s2.new_types and (s1.client == s2.client).all()
    assert not set(s1.new_types) & set(s1.val_types)
    assert (s1.role[np.isin(meta["type"], s1.new_types)] == "new").all()
    # every category keeps a known type
    known_cats = set(meta.loc[meta["type"].isin(s1.known_types), "category"])
    assert known_cats == set(meta["category"])


def test_unit_runs_and_is_deterministic(cfg):
    out1 = Unit(cfg, 0, "direct").run()
    out2 = Unit(cfg, 0, "direct").run()
    ep = out1["episodes"]
    assert len(ep) > 0
    for e in ep:
        for m, sc in e["methods"].items():
            assert -1.0001 <= sc["cos"] <= 1.0001, m
    for k in ["zero_shot", "fedlens_lite", "fedlens_h", "scpc_tau_b_m4", "scpc0_m4", "fedshap_default"]:
        assert k in ep[0]["methods"]
    a = [e["methods"]["scpc_tau_b_m4"]["cos"] for e in out1["episodes"]]
    b = [e["methods"]["scpc_tau_b_m4"]["cos"] for e in out2["episodes"]]
    assert np.allclose(a, b, atol=1e-6)
    assert "end_to_end" in out1 and out1["end_to_end"]["n_alerts"] > 0
