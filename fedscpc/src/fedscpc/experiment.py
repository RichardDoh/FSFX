"""One experimental unit: (dataset, seed, detector). Produces a JSON record with every method's scores.

Pipeline (each step documented in docs/METHODS.md):
 1. split + client assignment          6. Fed-SHAP fuzzy background
 2. federated quantile map + features  7. pseudo-new validation types: Sigma_0, probe noise, FedLENS tuning
 3. federated detector                 8. new-type episodes: all methods, K in {1,5,10}, run-disjoint
 4. federated background               9. end-to-end routing study (K = 5)
 5. amortised explainer, FastSHAP++   10. diagnostics, provenance, JSON
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch

from . import scpc as S
from .corrections import KRRCorrection, synthesise
from .data.prepare import load_prepared
from .data.splits import make_split
from .explainers import (Explainer, eff_project, explainer_input, fedlens_weights, fine_tune,
                         fine_tune_fastshap, train_explainer, train_fastshap)
from .federated import QuantileNormal, federated_background, federated_fuzzy_cmeans, select_features
from .metrics import auroc, deletion_insertion, distance_alignment, nc1, quality
from .models import Detector, get_device, train_detector
from .shapley import GameEvaluator, kernel_shap, paired_probe_values, permutation_shap, shapley_kernel_masks
from .utils import DATASET_IDS, DETECTOR_IDS, config_hash, file_sha256, provenance, rng_for, save_json, torch_seed

LOG = logging.getLogger(__name__)

PRIMARY_DI_METHODS = ["zero_shot", "finetune", "fedlens_x", "fedlens_h", "fedlens_lite"]


class Unit:
    """Holds all trained artefacts of one (dataset, seed, detector) unit."""

    def __init__(self, cfg: dict, seed: int, detector: str):
        self.cfg, self.seed, self.kind = cfg, seed, detector
        self.ds = cfg["dataset"]["name"]
        self.ds_id = DATASET_IDS.get(self.ds, 0)
        self.det_id = DETECTOR_IDS[detector]
        self.device = get_device(cfg)
        torch.set_num_threads(int(cfg["runtime"]["torch_threads"]))
        self.timings: dict = {}
        self.out: dict = {"dataset": self.ds, "seed": seed, "detector": detector,
                          "config_hash": config_hash(cfg), "provenance": provenance()}

    # ------------------------------------------------------------------ helpers
    def primary_m(self, locked: dict | None) -> int:
        grid = self.cfg["scpc"]["m_grid"]
        if locked and locked.get("m") in grid:
            return int(locked["m"])
        return 8 if 8 in grid else int(max(grid))

    def rng(self, *keys, detector_specific: bool = True):
        base = (self.ds_id, self.seed, self.det_id) if detector_specific else (self.ds_id, self.seed)
        return rng_for(*base, *keys)

    def targets(self, X: np.ndarray, M: int, *keys) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Permutation-SHAP attributions, predicted class t, efficiency total Delta."""
        if len(X) == 0:
            return np.zeros((0, self.D)), np.zeros(0, int), np.zeros(0)
        t = self.det.proba(X).argmax(1)
        phi = permutation_shap(self.ev, X, t, M, self.rng("shap", *keys))
        return phi, t, phi.sum(1)

    def gin(self, X: np.ndarray) -> np.ndarray:
        return explainer_input(self.det, X)

    def g_explain(self, X: np.ndarray, delta: np.ndarray, g: Explainer | None = None) -> np.ndarray:
        return (g or self.g).explain(self.gin(X), delta)

    # ------------------------------------------------------------------ 1-4
    def build(self):
        cfg = self.cfg
        t0 = time.perf_counter()
        Xraw, meta, feats = load_prepared(cfg["dataset"]["prepared_path"])
        self.out["data_sha256"] = file_sha256(cfg["dataset"]["prepared_path"])
        self.meta = meta
        sp = make_split(meta, cfg, self.seed)
        self.split = sp
        tr = np.where(sp.role == "train")[0]
        cl_idx = [tr[sp.client[tr] == k] for k in range(sp.n_clients)]
        qn = QuantileNormal(cfg["quantile"]["n_quantiles"]).fit([Xraw[i] for i in cl_idx])
        Xq = qn.transform(Xraw)
        sel = select_features([Xq[i] for i in cl_idx], cfg["dataset"]["corr_threshold"])
        self.X = Xq[:, sel]
        self.features = [feats[j] for j in sel]
        self.D, self.C = self.X.shape[1], len(sp.categories)
        self.cl_idx = cl_idx
        self.types = meta["type"].to_numpy()
        self.runs = meta["run"].to_numpy()
        self.out["split"] = {"categories": sp.categories, "new_types": sp.new_types, "val_types": sp.val_types,
                             "known_types": sp.known_types, "n_clients": sp.n_clients, **sp.info,
                             "n_features_used": self.D, "features": self.features}
        # ---- detector
        val = np.where(sp.role == "val")[0]
        clients = [(self.X[i], sp.y[i]) for i in cl_idx]
        self.det, dinfo = train_detector(self.kind, clients, self.C, cfg, self.device,
                                         torch_seed(self.ds_id, self.seed, self.det_id, "detector"),
                                         self.X[val], sp.y[val])
        self.det.fit_h_standardiser([self.X[i] for i in cl_idx])
        self.timings["detector_s"] = time.perf_counter() - t0
        test = np.where(sp.role == "test")[0]
        new = np.where(sp.role == "new")[0]
        from sklearn.metrics import balanced_accuracy_score
        p_test = self.det.proba(self.X[test]); p_new = self.det.proba(self.X[new])
        benign = 0                                   # categories sorted with benign first
        self.out["detector_metrics"] = {**dinfo,
                                "balanced_acc_test": float(balanced_accuracy_score(sp.y[test], p_test.argmax(1))),
                                "new_type_category_acc": float((p_new.argmax(1) == sp.y[new]).mean()),
                                "new_type_alert_rate": float((p_new.argmax(1) != benign).mean()),
                                "benign_false_alert_rate": float((p_test.argmax(1)[sp.y[test] == benign] != benign).mean())
                                if (sp.y[test] == benign).any() else None,
                                "mean_conf_test": float(p_test.max(1).mean()),
                                "mean_conf_new": float(p_new.max(1).mean())}
        # ---- background and game evaluator
        bc = cfg["background"]
        self.B = federated_background([self.X[i] for i in cl_idx], bc["n_points"], bc["client_max_windows"],
                                      self.rng("background", detector_specific=False))
        self.ev = GameEvaluator(self.det, self.B, cfg["shap"]["eval_batch_rows"])
        LOG.info("[%s s%d %s] D=%d C=%d clients=%d bal_acc=%.3f", self.ds, self.seed, self.kind, self.D, self.C,
                 sp.n_clients, self.out["detector_metrics"]["balanced_acc_test"])

    # ------------------------------------------------------------------ 5-6
    def train_explainers(self):
        cfg, sp = self.cfg, self.split
        t0 = time.perf_counter()
        ec = cfg["explainer"]
        rng = self.rng("explainer_sample", detector_specific=False)
        clients = []
        for k, idx in enumerate(self.cl_idx):
            rows = []
            for t in sp.known_types:
                ti = idx[self.types[idx] == t]
                if len(ti):
                    rows.append(rng.choice(ti, min(ec["windows_per_type_per_client"], len(ti)), replace=False))
            rows = np.concatenate(rows) if rows else np.zeros(0, int)
            if len(rows) == 0:
                continue
            phi, _, _ = self.targets(self.X[rows], cfg["shap"]["m_train"], "explainer", k)
            clients.append((self.gin(self.X[rows]), phi))
        self.g = train_explainer(clients, cfg, self.device, torch_seed(self.ds_id, self.seed, self.det_id, "g"))
        self.timings["explainer_s"] = time.perf_counter() - t0
        self.out["explainer"] = {"n_targets": int(sum(len(c[0]) for c in clients)), "n_params": self.g.n_params()}
        # known-type sanity: unadapted explainer on test windows of known types (reference targets)
        test = np.where(sp.role == "test")[0]
        kt = [i for t in sp.known_types for i in rng.choice(test[self.types[test] == t],
                                                            min(5, (self.types[test] == t).sum()), replace=False)]
        if kt:
            ref, _, dl = self.targets(self.X[kt], cfg["shap"]["m_ref"], "known_sanity")
            self.out["explainer"]["known_test"] = quality(self.g_explain(self.X[kt], dl), ref)
        # FastSHAP++ baseline
        t0 = time.perf_counter()
        fs_clients = []
        for idx in self.cl_idx:
            m = np.isin(self.types[idx], sp.known_types)
            if m.any():
                ii = idx[m]
                fs_clients.append(self.X[rng.choice(ii, min(2000, len(ii)), replace=False)])
        self.fastshap = train_fastshap(fs_clients, self.det, self.ev, cfg, self.device,
                                       torch_seed(self.ds_id, self.seed, self.det_id, "fastshap"))
        self.timings["fastshap_s"] = time.perf_counter() - t0
        # Fed-SHAP background (federated fuzzy c-means)
        bc = cfg["baselines"]
        V, w = federated_fuzzy_cmeans([self.X[i] for i in self.cl_idx], cfg["background"]["n_points"],
                                      bc["fedshap_fcm_m"], bc["fedshap_fcm_rounds"],
                                      self.rng("fcm", detector_specific=False))
        self.ev_fs = GameEvaluator(self.det, V, cfg["shap"]["eval_batch_rows"], weights=w)

    # ------------------------------------------------------------------ 7
    def episode_split(self, t: str, rep: int, n_support: int, n_query: int, tag: str):
        """Run-disjoint support/query pools for a type; independent of the detector."""
        rng = self.rng("episode", tag, t, rep, detector_specific=False)
        idx = np.where(self.types == t)[0]
        runs = np.unique(self.runs[idx])
        runs = runs[rng.permutation(len(runs))]
        h = len(runs) // 2
        a, b = (runs[:h], runs[h:]) if rep % 2 == 0 else (runs[h:], runs[:h])
        ia = idx[np.isin(self.runs[idx], a)]
        ib = idx[np.isin(self.runs[idx], b)]
        sup = rng.choice(ia, min(n_support, len(ia)), replace=False)
        qry = rng.choice(ib, min(n_query, len(ib)), replace=False)
        return sup, qry, ib

    def validation_stage(self):
        """Sigma_0, probe noise and candidate pool from pseudo-new validation types; FedLENS tuning."""
        cfg, sp = self.cfg, self.split
        sc, fc, ep = cfg["scpc"], cfg["fedlens"], cfg["episodes"]
        t0 = time.perf_counter()
        rng = self.rng("validation", detector_specific=False)
        rows = np.concatenate([rng.choice(np.where(self.types == t)[0],
                                          min(sc["val_windows_per_type"], (self.types == t).sum()), replace=False)
                               for t in sp.val_types]) if sp.val_types else np.zeros(0, int)
        if len(rows) < 3:
            raise RuntimeError("Too few validation windows; increase n_val_types")
        Pv, tv, dv = self.targets(self.X[rows], cfg["shap"]["m_train"], "valtargets")
        Rv = Pv - self.g_explain(self.X[rows], dv)
        S0 = Rv.T @ Rv / len(Rv)
        self.Sigma0 = S.shrink_cov(S0, np.eye(self.D), len(Rv), 5.0, sc["ridge"])
        self.cand = shapley_kernel_masks(self.D, sc["n_candidates"], self.rng("candidates", detector_specific=False),
                                         paired=False)
        Wv = paired_probe_values(self.ev, self.X[rows], tv, self.cand)
        self.s2_0 = S.probe_noise(Wv, Pv, S.design_rows(self.cand)) + 1e-12
        mmax = max(sc["m_grid"])
        self.design0 = S.greedy_aopt(self.Sigma0, self.cand, self.s2_0, mmax)
        self.out["validation"] = {"n_windows": len(rows), "zero_shot_cos": quality(Pv - Rv, Pv)["cos"],
                                  "sigma0_eff_rank": S.effective_rank(self.Sigma0),
                                  "probe_noise_ratio": float(self.s2_0.mean() / max((Pv ** 2).sum(1).mean(), 1e-300))}
        # ---- FedLENS tuning on pseudo-new validation types (per K band)
        self.tuned = {}
        results = {}
        for t in sp.val_types:
            for rep in range(fc["tuning_reps"]):
                sup, qry, _ = self.episode_split(t, rep, ep["support_pool"], ep["n_query_ref"], "tune")
                if len(sup) == 0 or len(qry) == 0:
                    continue
                Pq, _, dq = self.targets(self.X[qry], cfg["shap"]["m_train"], "tune_q", t, rep)
                Ps, _, ds_ = self.targets(self.X[sup], cfg["shap"]["m_train"], "tune_s", t, rep)
                for K in ep["K"]:
                    Kc = min(K, len(sup))
                    for sigma in fc["sigma_grid"]:
                        Z = synthesise(self.X[sup[:Kc]], sigma, ep["n_synthetic"], self.rng("tune_z", t, rep, K, sigma))
                        Pz, _, dz = self.targets(Z, cfg["shap"]["m_train"], "tune_z", t, rep, K, sigma)
                        Xp = np.vstack([self.X[sup[:Kc]], Z]); Pp = np.vstack([Ps[:Kc], Pz])
                        dp = np.concatenate([ds_[:Kc], dz])
                        for key, sc_ in self._tune_cell(Xp, Pp, dp, Kc, self.X[qry], Pq, dq).items():
                            results.setdefault((K, sigma) + key, []).append(sc_)
        for K in ep["K"]:
            best = {}
            for (k, sigma, variant, beta, lr, c), vals in results.items():
                if k != K:
                    continue
                m = float(np.mean(vals))
                if variant not in best or m > best[variant][0]:
                    best[variant] = (m, {"sigma": sigma, "beta": beta, "lr": lr, "c": c})
            fallback = {"sigma": 0.3, "beta": 1.0, "lr": 0.1, "c": 0.5}
            self.tuned[K] = {v: best[v][1] if v in best else dict(fallback)
                             for v in ["finetune", "fedlens_x", "fedlens_h", "fedlens_lite"]}
            if len(best) < 4:
                LOG.warning("K=%d: no tuning result for %s; using fallback", K, set(self.tuned[K]) - set(best))
        self.out["tuning"] = {str(K): v for K, v in self.tuned.items()}
        self.timings["validation_s"] = time.perf_counter() - t0

    def _tune_cell(self, Xp, Pp, dp, K, Xq, Pq, dq) -> dict:
        """Scores of every (variant, beta, lr, c) on one validation episode for a given synthetic set."""
        fc = self.cfg["fedlens"]
        M = len(Xp) - K
        out = {}
        hp, hq = self.det.h(Xp), self.det.h(Xq)
        # FedLENS-lite: no fine-tuning, h space, LOO length-scale (only sigma is tuned)
        R0 = Pp - self.g_explain(Xp, dp)
        g0q = self.g_explain(Xq, dq)
        lite = KRRCorrection(hp, R0, fc["krr_lambda"], fc["c_grid_loo"])
        out[("fedlens_lite", 0.0, 0.0, -1.0)] = quality(eff_project(g0q + lite(hq), dq), Pq)["cos"]
        for beta in fc["beta_grid"]:
            w = fedlens_weights(K, M, beta)
            for lr in fc["lr_grid"]:
                gft = fine_tune(self.g, self.gin(Xp), Pp, w, lr, fc["ft_steps"], fc["ft_clip"])
                Rp = Pp - gft.explain(self.gin(Xp), dp)
                gq = gft.explain(self.gin(Xq), dq)
                if beta == 0.0:
                    out[("finetune", beta, lr, 0.0)] = quality(gq, Pq)["cos"]
                for c in fc["c_grid"]:
                    kx = KRRCorrection(Xp, Rp, fc["krr_lambda"], [c])
                    kh = KRRCorrection(hp, Rp, fc["krr_lambda"], [c])
                    out[("fedlens_x", beta, lr, c)] = quality(eff_project(gq + kx(Xq), dq), Pq)["cos"]
                    out[("fedlens_h", beta, lr, c)] = quality(eff_project(gq + kh(hq), dq), Pq)["cos"]
        return out

    # ------------------------------------------------------------------ 8
    def run_episodes(self, locked: dict | None):
        cfg, sp = self.cfg, self.split
        ep, fc, sc = cfg["episodes"], cfg["fedlens"], cfg["scpc"]
        m_lock = self.primary_m(locked)
        records, diag = [], {"align_x": [], "align_h": [], "align_gamma": [], "probe_noise_ratio": [],
                             "sigma_tau_eff_rank": [], "mean_ft_new": []}
        self.registered = {}
        for t in sp.new_types:
            for rep in range(ep["reps"]):
                sup, qry, qhalf = self.episode_split(t, rep, ep["support_pool"], ep["n_query_ref"], "main")
                if len(sup) == 0 or len(qry) == 0:
                    LOG.warning("type %s rep %d: empty support or query (runs too few)", t, rep)
                    continue
                Xq = self.X[qry]
                Pq, tq, dq = self.targets(Xq, cfg["shap"]["m_ref"], "ref", t, rep)
                Ps, ts, ds_ = self.targets(self.X[sup], cfg["shap"]["m_train"], "sup", t, rep)
                gq = self.g_explain(Xq, dq)
                hq = self.det.h(Xq)
                # Fed-SHAP at every budget: independent of K, computed once per episode
                fedshap = {}
                for b in cfg["baselines"]["fedshap_budgets"]:
                    n_coal = 2 * self.D + 2048 if b == "default" else int(b)
                    fedshap[f"fedshap_{b}"] = kernel_shap(self.ev_fs, Xq, tq, n_coal, self.rng("fedshap", t, rep, b))
                for b in cfg["baselines"].get("fedshap_bgB_budgets", []):
                    n_coal = 2 * self.D + 2048 if b == "default" else int(b)
                    fedshap[f"fedshap_bgB_{b}"] = kernel_shap(self.ev, Xq, tq, n_coal, self.rng("fedshapB", t, rep, b))
                Wq_all = paired_probe_values(self.ev, Xq, tq, self.cand)          # all candidate probes
                hc = cfg["baselines"].get("h2h", {}) or {}
                self._h2h_q, self._h2h_ms = {}, {}
                if hc.get("enabled"):
                    from .h2h import query_baselines
                    self._h2h_q, self._h2h_ms = query_baselines(
                        self.ev, Xq, tq, dq, gq, hc, torch_seed(self.ds_id, self.seed, "h2h", t, rep))
                for K in ep["K"]:
                    Kc = min(K, len(sup))
                    res, extra = self._episode_methods(t, rep, K, Kc, sup, Ps, ds_, Xq, Pq, tq, dq, gq, hq,
                                                       Wq_all, fedshap, m_lock)
                    records.append({"type": t, "rep": rep, "K": K, "K_eff": Kc, "methods": res, **extra["meta"]})
                    if rep == 0 and K == ep["K"][-1]:
                        Es = np.vstack([self.X[sup], Xq]); Ph = np.vstack([Ps, Pq])
                        Ws = np.vstack([paired_probe_values(self.ev, self.X[sup], ts, self.cand[:8]), Wq_all[:, :8]])
                        diag["align_x"].append(distance_alignment(Es, Ph))
                        diag["align_h"].append(distance_alignment(self.det.h(Es), Ph))
                        diag["align_gamma"].append(distance_alignment(Ws, Ph))
                        diag["sigma_tau_eff_rank"].append(extra["sigma_eff_rank"])
                        eta = Wq_all - Pq @ S.design_rows(self.cand).T
                        diag["probe_noise_ratio"].append(float((eta ** 2).mean() / max((Pq ** 2).sum(1).mean(), 1e-300)))
                        diag["mean_ft_new"].append(float(self.det.proba(Xq)[np.arange(len(Xq)), tq].mean()))
                    if rep == 0 and K == cfg["end_to_end"]["K"]:
                        self.registered[t] = extra["state"] | {"qhalf": qhalf, "sup": sup[:Kc]}
        self.out["episodes"] = records
        self.out["diagnostics"] = {k: float(np.nanmean(v)) if len(v) else None for k, v in diag.items()}

    def _episode_methods(self, t, rep, K, Kc, sup, Ps, ds_, Xq, Pq, tq, dq, gq, hq, Wq_all, fedshap, m_lock):
        cfg = self.cfg
        fc, sc, ep = cfg["fedlens"], cfg["scpc"], cfg["episodes"]
        tune = self.tuned[K]
        Xs, Ps_k, ds_k = self.X[sup[:Kc]], Ps[:Kc], ds_[:Kc]
        res: dict = {}
        tm: dict = {}
        zcache: dict = {}

        def fitted(sigma):
            if sigma not in zcache:
                Z = synthesise(Xs, sigma, ep["n_synthetic"], self.rng("z", t, rep, K, sigma, detector_specific=False))
                Pz, _, dz = self.targets(Z, cfg["shap"]["m_train"], "z", t, rep, K, sigma)
                zcache[sigma] = (np.vstack([Xs, Z]), np.vstack([Ps_k, Pz]), np.concatenate([ds_k, dz]))
            return zcache[sigma]

        res["zero_shot"] = gq
        # nearest support example's Shapley values (sanity bound on simple reuse)
        nn_i = np.argmin(((Xq[:, None, :] - Xs[None]) ** 2).sum(-1), 1)
        res["nearest_support"] = Ps_k[nn_i]
        # fine-tuning on K
        p = tune["finetune"]
        t0 = time.perf_counter()
        g_ft = fine_tune(self.g, self.gin(Xs), Ps_k, fedlens_weights(Kc, 0, 0.0), p["lr"], fc["ft_steps"], fc["ft_clip"])
        res["finetune"] = g_ft.explain(self.gin(Xq), dq); tm["finetune"] = time.perf_counter() - t0
        # FedLENS-x and FedLENS-h (fine-tune on S u Z, then kernel correction with validated c)
        states = {"finetune": g_ft}
        for v, space in [("fedlens_x", "x"), ("fedlens_h", "h")]:
            p = tune[v]
            t0 = time.perf_counter()
            Xp, Pp, dp = fitted(p["sigma"])
            gv = fine_tune(self.g, self.gin(Xp), Pp, fedlens_weights(Kc, len(Xp) - Kc, p["beta"]), p["lr"],
                           fc["ft_steps"], fc["ft_clip"])
            Rp = Pp - gv.explain(self.gin(Xp), dp)
            Ep, Eq = (Xp, Xq) if space == "x" else (self.det.h(Xp), hq)
            kr = KRRCorrection(Ep, Rp, fc["krr_lambda"], [p["c"]])
            res[v] = eff_project(gv.explain(self.gin(Xq), dq) + kr(Eq), dq)
            tm[v] = time.perf_counter() - t0
            states[v] = (gv, kr, space)
        # FedLENS-lite (no fine-tuning; h space; LOO) and the input-space LOO analogue
        p = tune["fedlens_lite"]
        t0 = time.perf_counter()
        Xp, Pp, dp = fitted(p["sigma"])
        Hp = self.det.h(Xp)
        R0 = Pp - self.g_explain(Xp, dp)
        k_lite = KRRCorrection(Hp, R0, fc["krr_lambda"], fc["c_grid_loo"])
        res["fedlens_lite"] = eff_project(gq + k_lite(hq), dq); tm["fedlens_lite"] = time.perf_counter() - t0
        k_xloo = KRRCorrection(Xp, R0, fc["krr_lambda"], fc["c_grid_loo"])
        res["corr_x_loo"] = eff_project(gq + k_xloo(Xq), dq)
        states["fedlens_lite"] = (None, k_lite, "h")
        best_space = "h" if k_lite.loo_sse <= k_xloo.loo_sse else "x"
        k_best = k_lite if best_space == "h" else k_xloo
        res["corr_loo_space"] = res["fedlens_lite"] if best_space == "h" else res["corr_x_loo"]
        # FastSHAP++ fine-tuned on the support set
        g_fs = fine_tune_fastshap(self.fastshap, Xs, self.det, self.ev, fc["ft_steps"], cfg["baselines"]["fastshap_lr"],
                                  cfg["baselines"]["fastshap_coalitions"], torch_seed(self.ds_id, self.seed, t, rep, K))
        res["fastshap_pp_ft"] = g_fs.explain(self.gin(Xq), dq)
        res["fastshap_pp_zs"] = self.fastshap.explain(self.gin(Xq), dq)
        res.update(fedshap)
        res.update(getattr(self, "_h2h_q", {}))
        # ---------------- SCPC
        t0 = time.perf_counter()
        n = len(Xp)
        tp = self.det.proba(Xp).argmax(1)
        Wp_all = paired_probe_values(self.ev, Xp, tp, self.cand)
        Acand = S.design_rows(self.cand)
        s2_tau = (n * S.probe_noise(Wp_all, Pp, Acand) + sc["n0_noise"] * self.s2_0) / (n + sc["n0_noise"]) + 1e-12
        prior_b_q = eff_project(gq + k_best(hq if best_space == "h" else Xq), dq)
        Sig_b = S.shrink_cov(k_best.loo.T @ k_best.loo / n, self.Sigma0, n, sc["n0_cov"], sc["ridge"])
        Sig_a = S.shrink_cov(R0.T @ R0 / n, self.Sigma0, n, sc["n0_cov"], sc["ridge"])
        mmax = max(sc["m_grid"])
        des_b = S.greedy_aopt(Sig_b, self.cand, s2_tau, mmax)
        des_a = S.greedy_aopt(Sig_a, self.cand, s2_tau, mmax)
        tm["scpc_registration"] = time.perf_counter() - t0
        states_scpc = {}
        for m in sc["m_grid"]:
            for name, Sig, des, m0 in [("scpc_tau_b", Sig_b, des_b, prior_b_q), ("scpc_tau_a", Sig_a, des_a, gq)]:
                st = S.SCPCState.build(Sig, self.cand[des[:m]], s2_tau[des[:m]])
                res[f"{name}_m{m}"] = st.serve(m0, Wq_all[:, des[:m]], dq)
                if name == "scpc_tau_a" and m == m_lock:
                    Si = np.linalg.inv(Sig)
                    A_ = S.design_rows(self.cand[des[:m]]); eta = Wq_all[:, des[:m]] - Pq @ A_.T
                    s2_ = s2_tau[des[:m]]
                    e_pr, e_po = m0 - Pq, res[f"{name}_m{m}"] - Pq
                    nS = lambda E: np.sqrt(np.einsum("ij,jk,ik->i", E, Si, E))
                    noise = 0.5 * np.sqrt(((eta ** 2) / s2_).sum(1))
                    self._guarantee = {"frac_post_closer_euclid": float((np.linalg.norm(e_po, axis=1) <= np.linalg.norm(e_pr, axis=1)).mean()),
                                 "frac_post_closer_sigma": float((nS(e_po) <= nS(e_pr)).mean()),
                                 "prior_err_sigma": float(nS(e_pr).mean()), "post_err_sigma": float(nS(e_po).mean()),
                                 "noise_term": float(noise.mean()),
                                 "bound_holds_frac": float((nS(e_po) <= nS(e_pr) + noise + 1e-9).mean()),
                                 "rel_probe_noise": float((eta ** 2).sum(1).mean() / max((Pq ** 2).sum(1).mean() * m, 1e-300))}
                states_scpc[(name, m)] = st
            st0 = S.SCPCState.build(self.Sigma0, self.cand[self.design0[:m]], self.s2_0[self.design0[:m]])
            res[f"scpc0_m{m}"] = st0.serve(gq, Wq_all[:, self.design0[:m]], dq)
            states_scpc[("scpc0", m)] = st0
            # probe-only and scalar-combination baselines with a random (Shapley-kernel) design
            rnd = np.arange(m)
            Ar = Acand[rnd]
            ls_q = S.constrained_ls(Ar, Wq_all[:, rnd], dq)
            res[f"paired_ls_m{m}"] = ls_q
            ls_p = S.constrained_ls(Ar, Wp_all[:, rnd], dp)
            gp = self.g_explain(Xp, dp)
            u, w_ = (gp - ls_p).ravel(), (Pp - ls_p).ravel()
            lam = float(np.clip(u @ w_ / max(u @ u, 1e-300), 0, 1))
            res[f"scalar_combo_m{m}"] = lam * gq + (1 - lam) * ls_q
            # compute-matched open-loop control: FedLENS-lite + the same m probes, scalar weight fitted on P
            # using leave-one-out FedLENS-lite predictions at the fitted points (no in-sample optimism)
            lite_p = eff_project(Pp - k_lite.loo, dp)
            u2, w2 = (lite_p - ls_p).ravel(), (Pp - ls_p).ravel()
            lam2 = float(np.clip(u2 @ w2 / max(u2 @ u2, 1e-300), 0, 1))
            res[f"combo_lite_ls_m{m}"] = lam2 * res["fedlens_lite"] + (1 - lam2) * ls_q
        # ablations at the locked budget
        m = m_lock
        rnd = np.arange(m)
        st = S.SCPCState.build(Sig_b, self.cand[rnd], s2_tau[rnd])
        res[f"scpc_tau_b_rand_m{m}"] = st.serve(prior_b_q, Wq_all[:, rnd], dq)
        Siso = np.eye(self.D) * np.trace(Sig_b) / self.D
        st = S.SCPCState.build(Siso, self.cand[rnd], s2_tau[rnd])
        res[f"scpc_tau_b_iso_m{m}"] = st.serve(prior_b_q, Wq_all[:, rnd], dq)
        kg = KRRCorrection(Wp_all[:, rnd], R0, fc["krr_lambda"], fc["c_grid_loo"])
        res[f"krr_gamma_m{m}"] = eff_project(gq + kg(Wq_all[:, rnd]), dq)
        # ---------------- amendment A6 (anytime SCPC, reference-free certificate, certificate-driven switching)
        a6c = cfg.get("a6", {}) or {}
        a6rec = None
        if a6c.get("enabled") and K == a6c["K"]:
            from .anytime import run_a6
            des = des_a[:m_lock]
            Sig_post = S.posterior_cov(Sig_a, S.design_rows(self.cand[des]), s2_tau[des])
            to_cert = {k: res[k] for k in a6c["certify"] if k in res}
            a6_out, a6rec = run_a6(self.ev, Xq, tq, dq, Pq, to_cert, res[f"scpc_tau_a_m{m_lock}"], Sig_post,
                                   float(np.mean(s2_tau)), 2 * m_lock + 2, a6c,
                                   self.rng("a6", t, rep, K, detector_specific=False))
            res.update(a6_out)
        # ---------------- amendment A7 (PACE: probe-adaptive correction, open loop <-> closed loop)
        pc = cfg.get("pace", {}) or {}
        pace_rec, pace_state = None, None
        if pc.get("enabled"):
            from .pace import pace_methods
            pace_rec = {}
            space_feats = self._pace_spaces(Xp, Xq, hq, pc)
            W_des = Wq_all[:, des_b]
            err0 = ((prior_b_q - Pq) ** 2).sum(1)
            for sp_name, (Ep_, Eq_) in space_feats.items():
                pst, gsc = self._pace_build(Sig_b, des_b, s2_tau, Ep_, pc, sp_name)
                s_q = gsc(Eq_)
                prefix = "pace" if sp_name == pc["space"] else f"pace_{sp_name}"
                r_, rec_ = pace_methods(pst, prior_b_q, W_des, dq, s_q, pc["budgets"],
                                        self.rng("pace", sp_name, t, rep, K, detector_specific=False), prefix)
                res.update(r_)
                rec_["spearman_s_err0"] = _spearman(s_q, err0)
                pace_rec[sp_name] = rec_
                if sp_name == pc["space"]:
                    pace_state = (pst, gsc)
            pace_rec["err0"] = err0.tolist()
        # ---------------- scoring
        hc = cfg["baselines"].get("h2h", {}) or {}
        if hc.get("enabled") and hc.get("selective_budgets"):
            from .h2h import selective_baseline
            res.update(selective_baseline(self.ev, Xp, tp, Pp, self.g_explain(Xp, dp), getattr(self, "_h2h_q", {}),
                                          gq, dq, hc, torch_seed(self.ds_id, self.seed, "h2h_sel", t, rep, K)))
        scores = {k: quality(v, Pq) for k, v in res.items()}
        dcfg = cfg["deletion_insertion"]
        if dcfg["enabled"] and K == dcfg["K"]:
            di_methods = PRIMARY_DI_METHODS + [f"scpc_tau_b_m{m_lock}", f"scpc_tau_a_m{m_lock}", f"scpc0_m{m_lock}",
                                               "fedshap_default"]
            for k in di_methods:
                if k in res:
                    scores[k].update(deletion_insertion(self.ev, Xq, tq, res[k], dcfg["steps"]))
            scores["reference"] = {"cos": 1.0, **deletion_insertion(self.ev, Xq, tq, Pq, dcfg["steps"])}
        meta = {"best_loo_space": best_space, "c_lite": k_lite.c, "registration_s": tm,
                "h2h_ms_per_alert": getattr(self, "_h2h_ms", {}),
                "scpc_guarantee": self.__dict__.pop("_guarantee", None),
                "a6": a6rec,
                "pace": pace_rec,
                "state_bytes": {"fedlens_lite": k_lite.state_bytes(),
                                "scpc_serving": states_scpc[("scpc_tau_b", m_lock)].serving_bytes(),
                                "scpc_sigma": int(self.D * (self.D + 1) / 2 * 4),
                                "explainer_params_bytes": self.g.n_params() * 4}}
        state = {"g_ft": g_ft, "fedlens_x": states["fedlens_x"], "fedlens_h": states["fedlens_h"],
                 "fedlens_lite": k_lite, "k_best": (k_best, best_space),
                 "scpc_b": states_scpc[("scpc_tau_b", m_lock)], "scpc_a": states_scpc[("scpc_tau_a", m_lock)],
                 "proto_h": self.det.h(Xs).mean(0), "pace": pace_state}
        return scores, {"meta": meta, "state": state, "sigma_eff_rank": S.effective_rank(Sig_b)}

    # ------------------------------------------------------------------ PACE helpers (A7)
    def _pace_embed(self, X: np.ndarray, H: np.ndarray | None, space: str) -> np.ndarray:
        if space == "g":
            return self.g.hidden(self.gin(X))
        if space == "h":
            return self.det.h(X) if H is None else H
        return X

    def _pace_spaces(self, Xp, Xq, hq, pc) -> dict:
        spaces = [pc["space"]] + [s_ for s_ in pc.get("secondary_spaces", []) if s_ != pc["space"]]
        return {s_: (self._pace_embed(Xp, None, s_), self._pace_embed(Xq, hq, s_)) for s_ in spaces}

    def _pace_build(self, Sig, des, s2_tau, Ep, pc, space):
        """Registration-time only: standardisation and length-scale use P and the federated background B
        (no query windows, no labels). ell = median distance from P to its nearest background point, so an
        alert as far from P as typical traffic is gets s near its maximum and one inside P gets s near 1."""
        from .pace import GPScale, PACEState
        from .pace import _sqdist
        if not hasattr(self, "_pace_B"):
            self._pace_B = {}
        if space not in self._pace_B:
            self._pace_B[space] = self._pace_embed(self.B, None, space)
        EB = self._pace_B[space]
        mu, sd = Ep.mean(0), Ep.std(0) + 1e-8                   # standardise with registration statistics only
        Z, ZB = (Ep - mu) / sd, (EB - mu) / sd
        ell = float(np.median(np.sqrt(_sqdist(Z, ZB).min(1)))) / np.sqrt(2.0) + 1e-8
        gsc = GPScale(Z, pc.get("gp_lambda", self.cfg["fedlens"]["krr_lambda"]), ell,
                      tuple(pc.get("s_clip", [0.05, 100.0])))
        gsc.mu_, gsc.sd_ = mu, sd
        pst = PACEState(Sig, self.cand, des, s2_tau, pc["menu"])
        return pst, _StdScale(gsc)

    # ------------------------------------------------------------------ 9
    def end_to_end(self, locked: dict | None):
        cfg, sp = self.cfg, self.split
        ec = cfg["end_to_end"]
        if not ec["enabled"] or not self.registered:
            return
        m_lock = self.primary_m(locked)
        rng = self.rng("e2e", detector_specific=False)
        benign = 0
        test = np.where(sp.role == "test")[0]
        known_rows, new_rows, true_new = [], [], []
        for t in sp.known_types:
            ti = test[self.types[test] == t]
            if len(ti):
                known_rows += list(rng.choice(ti, min(ec["known_alerts_per_type"], len(ti)), replace=False))
        for t, st in self.registered.items():
            q = st["qhalf"]
            sel = rng.choice(q, min(ec["new_alerts_per_type"], len(q)), replace=False)
            new_rows += list(sel); true_new += [t] * len(sel)
        rows = np.array(known_rows + new_rows)
        is_new = np.array([False] * len(known_rows) + [True] * len(new_rows))
        true_t = np.array([""] * len(known_rows) + true_new, dtype=object)
        P = self.det.proba(self.X[rows])
        alert = P.argmax(1) != benign
        rows, is_new, true_t = rows[alert], is_new[alert], true_t[alert]
        if len(rows) == 0:
            return
        X = self.X[rows]
        ref, tx, dx = self.targets(X, cfg["shap"]["m_ref"], "e2e")
        H = self.det.h(X)
        # novelty score: distance to nearest known-type prototype in h (federated per-type means)
        tr = np.where(sp.role == "train")[0]
        protos = np.array([self.det.h(self.X[tr[self.types[tr] == t]]).mean(0) for t in sp.known_types
                           if (self.types[tr] == t).any()])
        dist_known = np.sqrt(((H[:, None] - protos[None]) ** 2).sum(-1)).min(1)
        calib = np.where(sp.role == "val")[0]
        calib = calib if len(calib) else tr[rng.choice(len(tr), min(2000, len(tr)), replace=False)]
        Hc = self.det.h(self.X[calib])
        thr = np.quantile(np.sqrt(((Hc[:, None] - protos[None]) ** 2).sum(-1)).min(1), ec["novelty_quantile"])
        new_names = list(self.registered)
        nprot = np.array([self.registered[t]["proto_h"] for t in new_names])
        nearest_new = np.array(new_names)[np.sqrt(((H[:, None] - nprot[None]) ** 2).sum(-1)).argmin(1)]
        routed = np.where(dist_known > thr, nearest_new, "")
        g0 = self.g_explain(X, dx)
        Wall = paired_probe_values(self.ev, X, tx, self.cand)

        def adapted(t: str, xi: np.ndarray, method: str) -> np.ndarray:
            st = self.registered[t]
            Xi, di, g0i, Hi, Wi = X[xi], dx[xi], g0[xi], H[xi], Wall[xi]
            if method == "finetune":
                return st["g_ft"].explain(self.gin(Xi), di)
            if method in ("fedlens_x", "fedlens_h"):
                gv, kr, space = st[method]
                return eff_project(gv.explain(self.gin(Xi), di) + kr(Xi if space == "x" else Hi), di)
            if method == "fedlens_lite":
                return eff_project(g0i + st["fedlens_lite"](Hi), di)
            if method == "scpc_tau_b":
                kb, sp_ = st["k_best"]
                m0 = eff_project(g0i + kb(Hi if sp_ == "h" else Xi), di)
                s = st["scpc_b"]
            else:
                m0, s = g0i, st["scpc_a"]
            idx = [int(np.where((self.cand == mk).all(1))[0][0]) for mk in s.S_masks]
            return s.serve(m0, Wi[:, idx], di)

        policies = {}
        for method in ["finetune", "fedlens_x", "fedlens_h", "fedlens_lite", "scpc_tau_b", "scpc_tau_a"]:
            for mode in ["routed", "oracle"]:
                route = routed if mode == "routed" else np.where(is_new, true_t, "")
                out = g0.copy()
                for t in new_names:
                    xi = np.where(route == t)[0]
                    if len(xi):
                        out[xi] = adapted(t, xi, method)
                policies[f"{method}_{mode}"] = out
        policies["unadapted"] = g0
        pc = cfg.get("pace", {}) or {}
        if pc.get("enabled") and all(self.registered[t].get("pace") for t in new_names):
            from .pace import calibrate_kappa
            E_all = self._pace_embed(X, H, pc["space"])
            e2e_pace = {}
            for mode in ["routed", "oracle"]:
                route = routed if mode == "routed" else np.where(is_new, true_t, "")
                groups = {}
                for t in new_names:
                    xi = np.where(route == t)[0]
                    if len(xi):
                        pst, gsc = self.registered[t]["pace"]
                        groups[t] = (xi, pst, gsc(E_all[xi]))
                for b in pc.get("e2e_budgets", [2]):
                    tag = f"b{b:g}".replace(".", "p")
                    kappa = calibrate_kappa([(g_[1], g_[2]) for g_ in groups.values()], b) if groups else 0.0
                    out, out_r = g0.copy(), g0.copy()
                    m_all = np.zeros(len(X), int)
                    for t, (xi, pst, s_) in groups.items():
                        m_all[xi] = pst.choose(s_, kappa)
                    rng_p = self.rng("pace_e2e", mode, b, detector_specific=False)
                    sel = np.where(route != "")[0]
                    m_rand = m_all.copy(); m_rand[sel] = rng_p.permutation(m_all[sel])
                    for t, (xi, pst, s_) in groups.items():
                        kb, sp_ = self.registered[t]["k_best"]
                        m0 = eff_project(g0[xi] + kb(H[xi] if sp_ == "h" else X[xi]), dx[xi])
                        Wd = Wall[xi][:, pst.design]
                        out[xi] = pst.serve(m0, Wd, dx[xi], s_, m_all[xi])
                        out_r[xi] = pst.serve(m0, Wd, dx[xi], s_, np.minimum(m_rand[xi], pst.menu[-1]))
                    policies[f"pace_{tag}_{mode}"] = out
                    policies[f"pace_rand_{tag}_{mode}"] = out_r
                    mis = (~is_new) & (route != "")
                    e2e_pace[f"{tag}_{mode}"] = {
                        "kappa": float(kappa), "mean_m_routed": float(m_all[sel].mean()) if len(sel) else None,
                        "mean_m_new_correct": float(m_all[is_new & (route == true_t)].mean()) if (is_new & (route == true_t)).any() else None,
                        "mean_m_known_misrouted": float(m_all[mis].mean()) if mis.any() else None}
            self.out.setdefault("pace_e2e", e2e_pace)
        st0 = S.SCPCState.build(self.Sigma0, self.cand[self.design0[:m_lock]], self.s2_0[self.design0[:m_lock]])
        policies["scpc0_all_alerts"] = st0.serve(g0, Wall[:, self.design0[:m_lock]], dx)
        res = {}
        for k, Phi in policies.items():
            mis = (~is_new) & (routed != "")
            res[k] = {"all": quality(Phi, ref)["cos"],
                      "known": quality(Phi[~is_new], ref[~is_new])["cos"] if (~is_new).any() else None,
                      "new": quality(Phi[is_new], ref[is_new])["cos"] if is_new.any() else None,
                      "known_misrouted": quality(Phi[mis], ref[mis])["cos"] if mis.any() else None}
        self.out["end_to_end"] = {
            "policies": res, "n_alerts": int(len(rows)), "n_known": int((~is_new).sum()), "n_new": int(is_new.sum()),
            "novelty_auroc": auroc(dist_known[is_new], dist_known[~is_new]),
            "known_misrouted_frac": float((routed[~is_new] != "").mean()) if (~is_new).any() else None,
            "n_known_misrouted": int(((~is_new) & (routed != "")).sum()),
            "new_correct_frac": float((routed[is_new] == true_t[is_new]).mean()) if is_new.any() else None}

    # ------------------------------------------------------------------ run
    def run(self, locked: dict | None = None) -> dict:
        t0 = time.perf_counter()
        self.build()
        self.train_explainers()
        self.validation_stage()
        self.run_episodes(locked)
        self.end_to_end(locked)
        tr = np.where(self.split.role == "train")[0]
        sub = tr[self.rng("nc1").choice(len(tr), min(5000, len(tr)), replace=False)]
        self.out["diagnostics"]["nc1"] = nc1(self.det.h(self.X[sub]), self.split.y[sub])
        self.out["locked"] = locked
        self.timings["total_s"] = time.perf_counter() - t0
        self.timings["detector_evaluations"] = int(self.ev.n_evals + self.ev_fs.n_evals)
        self.out["timings"] = self.timings
        return self.out


class _StdScale:
    """GPScale applied after the registration-time standardisation."""

    def __init__(self, gsc):
        self.gsc = gsc

    def __call__(self, E: np.ndarray) -> np.ndarray:
        return self.gsc((E - self.gsc.mu_) / self.gsc.sd_)


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def run_unit(cfg: dict, seed: int, detector: str, out_path: str | Path, locked: dict | None = None) -> dict:
    out = Unit(cfg, seed, detector).run(locked)
    save_json(out, out_path)
    return out
