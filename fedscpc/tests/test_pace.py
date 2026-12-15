import numpy as np
from fedscpc import scpc as S
from fedscpc.pace import GPScale, PACEState, calibrate_kappa, pace_methods


def _setup(D=9, n_cand=40, M=6, seed=0):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(D, D)); Sig = B @ B.T / D + 0.1 * np.eye(D)
    cand = rng.random((n_cand, D)) < 0.5
    s2 = rng.uniform(0.01, 0.1, n_cand)
    des = S.greedy_aopt(Sig, cand, s2, M)
    return rng, Sig, cand, s2, des


def test_reduces_to_scpc_and_open_loop():
    rng, Sig, cand, s2, des = _setup()
    D, n = len(Sig), 7
    st = PACEState(Sig, cand, des, s2, [0, 1, 2, 4, 6])
    m0 = rng.normal(size=(n, D)); delta = rng.normal(size=n); W = rng.normal(size=(n, len(des)))
    one = np.ones(n)
    for m in [2, 4, 6]:
        ref = S.SCPCState.build(Sig, cand[des[:m]], s2[des[:m]]).serve(m0, W[:, :m], delta)
        got = st.serve(m0, W, delta, one, np.full(n, m))
        assert np.allclose(got, ref, atol=1e-8)
    open_loop = S.SCPCState.build(Sig, cand[des[:0]], s2[des[:0]]).serve(m0, W[:, :0], delta)
    assert np.allclose(st.serve(m0, W, delta, one, np.zeros(n, int)), open_loop)
    assert np.allclose(st.serve(m0, W, delta, one, np.zeros(n, int)).sum(1), delta)


def test_trace_matches_posterior_cov_with_scale():
    rng, Sig, cand, s2, des = _setup(seed=1)
    st = PACEState(Sig, cand, des, s2, [0, 2, 4, 6])
    for s in [0.3, 1.0, 4.0]:
        for m in [0, 2, 4, 6]:
            P = S.posterior_cov(s * Sig, S.design_rows(cand[des[:m]]), s2[des[:m]])
            assert np.isclose(st.trace_post(m, np.array([s]))[0], np.trace(P), rtol=1e-8)


def test_more_uncertain_alerts_get_more_probes_and_budget_is_met():
    rng, Sig, cand, s2, des = _setup(seed=2)
    st = PACEState(Sig, cand, des, s2, [0, 1, 2, 4, 6])
    s = np.linspace(0.05, 5, 50)
    k = calibrate_kappa([(st, s)], 2.0)
    m = st.choose(s, k)
    assert m.mean() <= 2.0 + 1e-9 and m.mean() > 1.0
    assert np.all(np.diff(m) >= 0)                     # monotone in s
    res, rec = pace_methods(st, rng.normal(size=(50, len(Sig))), rng.normal(size=(50, len(des))),
                            rng.normal(size=50), s, [1, 2], rng)
    assert sorted(rec["b2"]["m"]) == sorted(np.array(rec["b2"]["m"]).tolist())
    assert {"pace_b2", "pace_rand_b2", "pace_unif_b2", "pace_b1"} <= set(res)


def test_gp_scale_small_near_support_large_far():
    rng = np.random.default_rng(3)
    E = rng.normal(size=(30, 5))
    gs = GPScale(E, 0.1, None)
    near, far = gs(E[:3] + 1e-3), gs(E[:3] + 50)
    assert np.all(near < far)
