# Amendment A6: anytime SCPC, a reference-free fidelity certificate, and certificate-driven switching

**Dated:** 2026-12-13. Written, committed and archived **before any run on seeds 30–34**. A5 (`PREREGISTRATION_A5.md`) and
its lock (`configs/locked_A5.json`: prior a, m = 4) are unchanged and are reused here.

## Why an amendment
The three ideas below were conceived after the A5 confirmatory results were seen (in particular, after observing that
background-matched KernelSHAP at its default budget is more faithful than SCPC). They are therefore tested on fresh seeds
that have never been run (30–34), with every hypothesis, threshold and analysis fixed in this file and in
`scripts/analyse_a6.py` (committed together).

## What is tested
Notation as in `src/fedscpc/anytime.py`. Paired probe w_S = v(S) − v(S^c), a_S = 1_S − 1_{S^c}, S ~ μ (Shapley kernel).

1. **Anytime SCPC.** The SCPC posterior at the locked budget (cost 2m+2 = 10 coalition evaluations) is updated by
   Gaussian conditioning on n further random paired probes (noise variance = mean SCPC probe-noise estimate on the
   support set). n = 0 is SCPC; n → ∞ converges to the Shapley values. Compared with paired KernelSHAP from scratch
   (exact efficiency) on **the same coalition stream at equal cost** (anytime with n pairs ↔ KernelSHAP with n + 4 pairs).
2. **Reference-free certificate (evaluation metric).** For any explanation f of an alert,
   ‖f − φ*‖² ≤ U(f) = (L̂_p(f̃) + z·se)/(4a) + (Δ − 1ᵀf)²/D, with L_p the paired Shapley-kernel loss,
   a = P(i∈S) − P(i,j∈S), z = 2.326, estimated on 512 paired coalitions drawn independently of every estimate certified.
   The certified cosine bound is √(1 − U/‖f‖²). It needs no reference attributions. Basis: the identity
   L_p(f) − L_p(φ*) = 4a‖f − φ*‖² for efficient f (proved and unit-tested in this repository; the unpaired analogue
   underlies the Leverage SHAP analysis of Musco & Witter, ICLR 2025).
3. **Certificate-driven switching.** Probes arrive in batches (16, 16, 32, 64, 128, 256, 512 pairs); each batch first
   certifies the current estimate, then is absorbed; stop at certified cosine ≥ target (0.90, 0.95).

## Design
Seeds 30–34; three datasets; both detectors; new attack types; K = 5; reps as in A5; profile `configs/profiles/a6.yaml`
(reference: 256 permutations; Fed-SHAP at its default budget; no head-to-head or deletion curves). Unit of analysis and
statistics as in A5: type-level means, hierarchical bootstrap (90% CI, seeds within dataset), cluster sign-flip tests.

## Hypotheses and decision rules
| | Hypothesis | Decision rule |
|---|---|---|
| H1 | At equal cost of 42 coalition evaluations, anytime SCPC (16 pairs) is more faithful (cosine) than paired KernelSHAP (20 pairs). | Holm p < 0.05 and 90% CI lower bound > 0 |
| H2 | At 1,034 evaluations (anytime 512 pairs vs KernelSHAP 516), anytime SCPC is non-inferior, margin 0.005. | Holm p < 0.05 (shift +0.005) and CI lower bound > −0.005 |
| H3 | The certificate is valid: ‖f − φ_ref‖² ≤ U(f) for the methods {zero-shot explainer, FedLENS-lite, FedLENS-h, SCPC (a, m=4), SCPC-0, Fed-SHAP default}. | pooled coverage ≥ 0.95 and every method ≥ 0.90 (descriptive criterion) |
| H4 | The certificate ranks explainers without a reference: Spearman ρ between per-unit method means of the certified error estimate and of the reference error. | mean ρ ≥ 0.8 and 90% CI lower bound > 0.5 |
| H5 | At target 0.95, switching from SCPC certifies more cheaply than switching from scratch (KernelSHAP). | Holm p < 0.05 on the log cost ratio and CI lower bound > 0 |

Holm correction over H1, H2, H5. Every outcome is reported whatever it is, including failures.

## Known limitations fixed in advance
- Coverage is judged against a 256-permutation reference, which has its own error; the certificate of the reference
  itself is reported as a check.
- The certificate is one-sided and uses a normal approximation (z = 2.326, nominal 99%); validity rests on H3.
- Novelty claim, as of 2026-12-13 and qualified: the identity is known in substance; to our knowledge, based on the
  literature examined, using it as a per-explanation reference-free certificate for amortized/federated explainers,
  and the certified anytime refinement of an SCPC posterior, have not been reported. The full texts of the closest
  papers must be read before submission.

## Deviations
| Date | Deviation | Reason |
|---|---|---|
