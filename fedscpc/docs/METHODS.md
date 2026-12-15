# Methods implemented, and how they map to the paper

Equation and theorem numbers refer to the SCPC technical report (`scpc_report.pdf`, 2 Dec 2026).

## Pipeline per unit (`src/fedscpc/experiment.py::Unit.run`)
| Step | Code | Description | Source |
|---|---|---|---|
| Split | `data/splits.py` | new / validation / known types per (dataset, seed); runs → train/val/test per known type (25% test, 12.5% val); clients by device or Dirichlet(0.5) over runs; independent of the detector | FedLENS |
| Quantile map | `federated.QuantileNormal` | client quantiles (101 levels) averaged by counts, then Φ⁻¹ | FedLENS |
| Features | `federated.select_features` | zero-variance and \|corr\| > 0.98 removal from pooled client moments | FedLENS |
| Detector (direct) | `models.train_detector` | 512-256-128 MLP, FedAvg, cross-entropy, class-balanced resampling | FedLENS phase II |
| Detector (distilled) | `models.train_detector` | histogram-GBDT teacher; MLP regresses centred log-probs by FedAvg; FedDF server distillation on 300 Gaussian samples per category | FedLENS |
| Background | `federated.federated_background` | client k-means (12), server weighted k-means | FedLENS |
| Reference SHAP | `shapley.permutation_shap` | antithetic permutation sampling; M = 16 targets, M = 64 references | FedLENS |
| Explainer g | `explainers.train_explainer` | (D+C)-128-128-D MLP, FedAvg 60 × 20 steps, targets × 10 | FedLENS |
| Efficiency | `explainers.eff_project` | Euclidean projection on 1'φ = Δ | FedLENS / FastSHAP |
| Synthesis | `corrections.synthesise` | 40 jittered / blended neighbours | FedLENS |
| Fine-tuning | `explainers.fine_tune` | 20 SGD steps, weights 1/K and β/M over (1+β), clip 5 | FedLENS |
| KRR correction | `corrections.KRRCorrection` | Gaussian kernel, λ = 0.1, ℓ = c√d; validated c (x, h) or LOO c (lite) | FedLENS |
| FedLENS-x / -h / -lite | `experiment._episode_methods` | as in the phase II manuscript, Table "variants" | FedLENS |
| SCPC | `scpc.py` | Definition 1 / Eq. (5): exact efficiency conditioning, Gaussian conditioning on paired probes | report §7 |
| Σ₀ | `experiment.validation_stage` | pooled second moment of g's residuals on pseudo-new validation types, shrunk | report Eq. (3) |
| Σ_τ | `experiment._episode_methods` | LOO residuals of the prior mean on S ∪ Z, shrunk to Σ₀ (n₀ = 20) | report Eq. (3) |
| Probe noise | `scpc.probe_noise` | per-candidate mean (w − aᵀφ)² on fitted points, shrunk to validation estimate | report §7 step 6 |
| Design | `scpc.greedy_aopt` | greedy A-optimal from 256 Shapley-kernel candidates (rank-one updates) | report §7 step 6 |
| Fed-SHAP | `federated.federated_fuzzy_cmeans` + `shapley.kernel_shap` | fuzzy c-means background (12, m = 2, 30 rounds) + constrained KernelSHAP with paired Shapley-kernel sampling | Ducange et al. 2026 (re-implemented) |
| FastSHAP++ | `explainers.train_fastshap` | FedAvg FastSHAP objective, matched value function, non-private; fine-tuned on S | Bonsignori et al. 2025 (re-implemented) |
| End-to-end | `experiment.end_to_end` | alerts = predicted non-benign; novelty = distance to nearest known prototype in h, threshold = 95th percentile on validation runs; routed to nearest new-type support prototype | FedLENS phase II |

## Data definitions (identical to FedLENS)
The `fsfx_*` adapters port FedLENS's loaders (`fsfx-lle/notebooks/cells/c02_data.py`, `c02b_multidata.py`):
- **CIC IIoT 2025:** type = `label4`, category = `label2`, benign from `label1`; run = `label_full`; the benign
  capture is split into 3-minute runs; device = `device_name`; types with < 30 windows dropped; signed log1p.
  Sites: devices over 12 sites, 2 unseen, with FedLENS's category-coverage swap.
- **CICIoMT2024:** types and categories from `file_list.csv` (training captures only); run = 200-window block of one
  capture file; at most 6,000 windows per type. Sites: Dirichlet(0.5) over runs per type, 10 sites, 2 unseen.
- **Edge-IIoTset:** identifiers dropped, protocol fields one-hot encoded, exact duplicates removed, 6,000 per type;
  run = random 50-row group (the file is shuffled and has no capture IDs). Sites as for CICIoMT2024.

## Remaining deviations from the FedLENS implementation (state these in the paper)
1. **Fixed data sample:** FedLENS re-drew the CICIoMT2024 blocks and Edge-IIoTset caps for every seed; here they are
   drawn once (seed 0) so all seeds and both stages use the same prepared table.
2. **Run splits per type** (FedLENS stratified CIC IIoT 2025 runs per category).
3. **New-type eligibility:** a new or validation type must have >= 2 runs and cannot be the last known type of
   its category (FedLENS drew new types uniformly).
4. **Input map:** federated quantile-normal map (FedLENS phase II detector); it is invariant to FedLENS's
   monotone log1p/standardisation, so the order of these steps does not matter.
5. **Detector local epochs:** default 2 (FedLENS: 10) for Colab cost. Set `detector.local_epochs=10` to match.
6. **FastSHAP++ schedule:** 30 rounds x 10 local steps of 32 windows x 16 coalitions.
7. **Tuning targets:** FedLENS hyper-parameters are tuned on validation-type queries scored against 16-permutation targets.
8. **Fitted set:** the FedLENS-x/-h correction is always fitted on S u Z (phase II), also when beta = 0.
9. **Unseen-site and multi-site pooling experiments** of FedLENS v6 are not re-run (not needed for A5);
   unseen sites are still excluded from training, as in FedLENS.

**Edge-IIoTset caveat (applies to FedLENS too):** its runs are random row groups, so "run-disjoint" support and
query are only row-disjoint on this dataset; near-duplicate windows can fall on both sides.

## Determinism
All randomness comes from `utils.rng_for(dataset, seed, [detector], component, ...)`. Splits, episodes, synthetic
neighbours and candidate pools do not depend on the detector. A full unit is bit-reproducible on a given machine
and software stack (tested in `tests/test_pipeline.py`); across machines, floating-point differences can change
results slightly (FedLENS phase II, amendment A4).

## Revision analyses (v1.3.0; secondary, not part of the registered A5 tests)

Requested by the internal review of the manuscript. Run with `notebooks/fedscpc_revision.ipynb`.

- **Fed-SHAP with the reference background** (`fedshap_bgB_{256,default}`): KernelSHAP on the same value function
  (background B) as the reference attributions, removing the background mismatch that disadvantages Fed-SHAP's own
  fuzzy-c-means background.
- **Compute-matched control** (`combo_lite_ls_m{m}`): FedLENS-lite blended with the paired least-squares estimate
  from the *same number* of random probes; the scalar weight is fitted on the registration points using
  leave-one-out FedLENS-lite predictions. Isolates the value of SCPC's structured prior and design from the value
  of simply having probes.
- **P4 on misrouted alerts only**: end-to-end quality on known-type alerts the router sent to a new type, with counts.
- **Guarantee diagnostics** (per episode, locked SCPC): fraction of alerts whose posterior is closer to the
  reference than the prior (Euclidean and Sigma^-1 norms), and coverage of the Theorem 3 bound.
- **Head-to-head on all datasets** and **25-client scaling** (CICIoMT2024).
- **Model sizes** (`model_sizes.csv`): parameter counts and float32 sizes from each run's feature and category counts.
- **Alert rates** (`scripts/alert_rate.py`): windows per device per second from CIC IIoT 2025 timestamps, against
  measured per-alert serving time.
- **Statistics**: cluster sign-flip permutation tests (seeds within dataset as exchangeable clusters; exact
  enumeration; with 15 clusters the smallest attainable p is 1/32768) replace the type-level Wilcoxon p-values,
  which treated correlated types as independent.
