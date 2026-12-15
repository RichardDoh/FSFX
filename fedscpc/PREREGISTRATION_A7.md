# Amendment A7: PACE, probe-adaptive correction of explainers (open loop ↔ closed loop in one model)

**Dated:** 2026-12-14. Written and committed **before any run on seeds 40–44** and before any PACE run on real data.
A5 (`PREREGISTRATION_A5.md`), its lock (`configs/locked_A5.json`: prior a, m = 4) and A6 are unchanged.

## Why an amendment
PACE was conceived after the A5 and A6 results were seen (in particular, after observing that the open-loop
FedLENS correction is the m = 0 end of SCPC's probe-budget curve and that fixed-budget SCPC spends the same number of
probes on every alert). It is therefore tested on fresh seeds that have never been run (40–44). The model, the
hypotheses, the thresholds and the analysis (`scripts/analyse_pace.py`) are fixed in this file and committed together.

**Disclosure.** The rule that sets the length-scale of s(x) (below) was changed once before this file was written,
after a smoke test on the synthetic toy dataset only (the first rule, a median heuristic over the registration points,
gave the same s to every alert). No real dataset was used for that change, and no real-data PACE result exists.

## The model (notation as in `src/fedscpc/pace.py`)
For an alert x routed to new type τ, φ*(x) ~ N(μ0(x), s(x) Σ_τ), conditioned exactly on 1ᵀφ = Δ(x), with paired probes
y = A_m φ + η, η ~ N(0, diag(s²_τ)).
- μ0 = the open-loop FedLENS mean (SCPC prior b: explainer + leave-one-out-chosen kernel correction); Σ_τ = Sig_b;
  probes = the first m rows of the single nested greedy A-optimal design used by SCPC prior b.
- s(x) = GP predictive variance at x of a unit-variance Gaussian kernel fitted at the registration points P, divided by
  the mean leave-one-out predictive variance at P, clipped to [0.05, 100]. **Pre-registered space: the explainer's last
  hidden layer ("g")**, standardised with P's statistics. Length-scale: median over P of the distance to the nearest
  federated-background point, divided by √2. Everything is computed at registration; no labels, no query windows.
- Probe count, chosen **before** querying: m(x) = argmin over {0, 1, 2, 4, 8, 16} of tr Σ_post(m; s(x)) + κ m.
  κ is the smallest value whose mean m over the batch of alerts of that type in the episode is ≤ the budget b
  (label-free). m = 0 for every alert gives FedLENS (prior b); m = M and s = 1 for every alert gives SCPC (prior b).

## Methods compared (all from the same run and the same probe values)
| Name | Meaning |
|---|---|
| `pace_b{b}` | PACE, budget b ∈ {1, 2, 4} mean probes per alert |
| `pace_rand_b{b}` | Same multiset of probe counts, randomly permuted across the alerts (allocation control) |
| `pace_s1_b{b}` | PACE's allocation, served with s = 1 (separates allocation from rescaling) |
| `pace_unif_b{b}` | Every alert gets exactly b probes, served with s(x) |
| `pace_x_*`, `pace_h_*` | s(x) computed in the input space / detector layer (exploratory) |
| `scpc_tau_b_m{2,4,8,16}`, `fedlens_lite`, `corr_loo_space` | As in A5 |

## Design
Seeds 40–44; datasets Edge-IIoTset, CICIoMT2024, CIC IIoT 2025; detectors direct and distilled (confirmatory); GBDT
(exploratory, same seeds, if run). New attack types; K ∈ {1, 5, 10}; reps as in A5; 10 query windows per episode
(A5: 5), so that the adaptive rule has alerts to allocate across. Profile `configs/profiles/a7.yaml`. Unit of analysis
and statistics as in A5: type-level means (averaged over K and reps), hierarchical bootstrap (90% CI; seeds within
dataset), one-sided cluster sign-flip tests, Holm correction over H1–H4.

## Hypotheses and decision rules (b = 2 unless stated)
| | Hypothesis | Decision rule |
|---|---|---|
| H1 | Allocation matters: `pace_b2` is more faithful (cosine) than `pace_rand_b2`. | Holm p < 0.05 and 90% CI lower bound > 0 |
| H2 | Adaptive beats uniform at the same budget: `pace_b2` > `pace_unif_b2`. | Holm p < 0.05 and CI lower bound > 0 |
| H3 | Detector-independent gain over open loop: `pace_b2` > `fedlens_lite`, **for each detector separately**. | Holm p < 0.05 and CI lower bound > 0 for both direct and distilled |
| H4 | No harm on misrouted known-type alerts (end-to-end, routed): cosine of `pace_b2_routed` on known alerts sent to a new type is not lower than the unadapted explainer's by more than 0.01. Unit: run. | Holm p < 0.05 (shift +0.01) and CI lower bound > −0.01 |

Secondary (reported, not confirmatory): `pace_b2` vs `scpc_tau_b_m4` (twice the mean budget; non-inferiority margin
0.01); the same contrasts at b = 1 and b = 4; `pace_s1_b2` vs `pace_b2`; spaces g vs x vs h; Spearman correlation of
s(x) with the open-loop squared error (calibration of s); mean probes given to misrouted known alerts vs correctly
routed new-type alerts; GBDT detector.

## What would count as failure
If H1 or H2 fails, the paper reports that adaptive allocation adds nothing over a fixed small budget, and PACE is not
presented as an improvement over SCPC. If H3 fails for a detector, detector independence is not claimed for PACE.
All outcomes are reported, including failures.
