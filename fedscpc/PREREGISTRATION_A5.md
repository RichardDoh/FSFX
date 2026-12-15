# Pre-registration amendment A5: Shapley-Consistent Posterior Correction (SCPC)

**Status:** to be committed (git) *before* any confirmatory run. Dated: ____ (fill in at commit).
**Relation to earlier registration:** the FedLENS pre-registration (`fsfx2/PREREGISTRATION.md`, amendments A1–A4) and its
results are left untouched. A5 governs new seeds only and is analysed separately.

## 1. Research questions
- **RQ1** Does SCPC improve new-type explanation fidelity over FedLENS-lite and FedLENS-h on real data, with both detectors?
- **RQ2** Does it remove FedLENS's detector dependence (FedLENS phase II: H2 and H3 failed with the direct detector)?
- **RQ3** Is its per-alert cost acceptable on a server core and on edge hardware?
- **RQ4** (descriptive) Which mechanism explains FedLENS's detector dependence?

## 2. Stages and seeds
| Stage | Seeds | Purpose |
|---|---|---|
| `dev` | 100 | choose the SCPC configuration by the rule in §3; nothing else is chosen on these data |
| `confirm` | 20, 21, 22, 23, 24 (never used before) | all hypothesis tests |

Datasets: Edge-IIoTset, CICIoMT2024, CIC IIoT 2025. Detectors: direct and distilled (identical splits per seed).
Episodes: K ∈ {1, 5, 10}, 2 repetitions, run-disjoint support (pool of 10) and query (5 windows), references with
M_ref = 64 antithetic permutations (validated in FedLENS Experiment 1).

## 3. Locked decision rule (implemented in `fedscpc.analysis.hypotheses.decide_lock`)
Candidates, in order of simplicity: (prior a, m=4), (prior b, m=4), (prior a, m=8), (prior b, m=8).
Prior (a): unadapted explainer as prior mean; prior (b): LOO-selected FedLENS kernel correction as prior mean.
**Choose the first candidate whose pooled development mean cosine (datasets weighted equally, both detectors) is within
0.005 of the best candidate.** `scripts/lock.py` writes `configs/locked_A5.json` with the SHA-256 of every development
result file; that file is committed before `confirm` runs, and each confirmatory result records its hash.

## 4. Hypotheses (unit = new type within dataset × seed, averaged over repetitions and K)
Let SCPC* be the locked method.
- **P1** SCPC* > FedLENS-lite, direct detector (superiority, one-sided).
- **P2** SCPC* > FedLENS-lite, distilled detector.
- **P3** SCPC* non-inferior to FedLENS-h, margin δ = 0.01 cosine, tested separately for each detector.
- **P4** End-to-end pipeline (K = 5, realistic routing), known-type alerts: SCPC with prior (a) non-inferior to the
  unadapted explainer, δ = 0.01, unit = run, each detector.
- **P5** Median per-alert latency of SCPC with m = 4 ≤ 2 ms on one server core and ≤ 15 ms on one Raspberry Pi 4 core
  (`scripts/timing_edge.py`, D = 61).

Inference: 90% hierarchical-bootstrap CIs (datasets fixed strata; seeds within dataset; types within seed;
4,000 resamples). Superiority is claimed when the CI lower bound > 0, non-inferiority when it is > −δ; in both cases
the one-sided Wilcoxon signed-rank p-value (shifted by δ for non-inferiority), Holm-adjusted over all P1–P4 tests,
must be < 0.05.

## 5. Pre-stated interpretation
- A manuscript proposing SCPC as a method is warranted only if **P1, P3 and P4** are supported.
- If P1 fails while P2 holds: detector independence is **not** achieved and must not be claimed.
- If P3 fails: SCPC is reported as a cost–fidelity operating point, not an improvement over FedLENS-h.
- If P5 fails on the Raspberry Pi: no claim of gateway deployability.
- All outcomes are reported, including failures.

## 6. Secondary analyses (descriptive, no multiplicity control)
Probe budget frontier m ∈ {2, 4, 8, 16} against Fed-SHAP at 8–2048 coalitions; ablations (A-optimal vs random design;
learned vs isotropic covariance; prior a vs b; SCPC-0 without support); baselines (fine-tuning, FedLENS-x, FastSHAP++,
nearest-support, paired least squares, scalar combination, game-sketch kernel correction); deletion/insertion at K = 5;
per-K results.

## 7. Mechanism study (RQ4)
M1 rank alignment of x-, h- and probe-space distances with Shapley distances; M2 NC1 of the penultimate layer;
M3 FedLENS-h − FedLENS-x stratified by f_t(x) (saturation); M4 relative probe noise ‖η‖²/‖φ‖²; M5 effective rank of Σ_τ.

## 8. Deviations
Any deviation from this document after the lock is recorded below with date and reason, and reported in the paper.

| Date | Deviation | Reason |
|---|---|---|
| 2026-12-10 | Development stage for CIC IIoT 2025 (seed 100, both detectors) crashed in the split's category-coverage swap (code defect: a site was read from a new-type row). The lock was decided on CICIoMT2024 and Edge-IIoTset only (selected: prior a, m = 4; dev means 0.968 / 0.969 / 0.971 / 0.973 for a4 / b4 / a8 / b8). | Defect fixed after the confirmatory runs (regression test added). No confirmatory unit executed the defective path (0 swaps in all 30 units), so confirmatory results are unaffected. Sensitivity: all four lock candidates satisfy the P1 and P3 criteria on the confirmatory data, so the conclusions do not depend on the lock. |
| 2026-12-10 | P5 assessed on the Colab server CPU only; Raspberry Pi 4 timing not yet measured. | P5 is reported as partially assessed until the Pi measurement is added. |
| 2026-12-12 | Lock sensitivity: the CIC IIoT 2025 development stage was re-run with the corrected code (seed 100, both detectors, no lock). With all three datasets the pre-registered rule selects prior a, m = 8 (pooled dev means a4 0.9289, b4 0.9272, a8 0.9368, b8 0.9351), not the committed prior a, m = 4. | The confirmatory tests used the more conservative configuration (fewer probes, smaller effect). Post hoc, prior a with m = 8 meets the P1-P3 criteria on the confirmatory data (vs FedLENS-lite +0.047 / +0.049; vs FedLENS-h +0.052 / +0.050, direct / distilled, 90% CIs above 0). P4 was tested only for m = 4. The registered result remains the m = 4 test. |

| 2026-12-12 | Statistics: the registered one-sided Wilcoxon tests over types treat types sharing a seed as independent. After internal review they are replaced in the manuscript by exact one-sided cluster sign-flip permutation tests over dataset-seed clusters (Holm over six tests); CI criteria unchanged; no decision changes (all Holm-adjusted p = 1.8e-4, the minimum attainable). |
| 2026-12-12 | Revision analyses (fedscpc 1.3.0, post hoc, secondary): Fed-SHAP scored with background B, FedLENS-lite + probes compute-matched control, P4 on misrouted known alerts, per-alert guarantee diagnostics, head-to-head on all datasets, 25-client scaling (CICIoMT2024), alert rates from CIC IIoT 2025 timestamps. Run on seeds 20-24 into separate folders; not part of the confirmatory tests. |
| 2026-12-13 | Revision run completed in Colab (fedscpc 1.3.1, `reproduce_paper.ipynb`). The confirmatory results reproduced the registered run exactly (identical lock hash, data checksums and every P1–P4 estimate). Added one derived quantity to `make_paper.py` (v1.3.2): the share of the FedLENS-lite → KernelSHAP-with-reference-background gap closed by SCPC. No result file was changed. |
