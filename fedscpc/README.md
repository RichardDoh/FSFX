# fedscpc — Shapley-Consistent Posterior Correction for few-shot federated explanation

Code behind *"Shapley-Consistent Posterior Correction for few-shot federated explanation of new attack types in
IoT intrusion detection"* (in preparation). It re-implements the FedLENS family (FedLENS-x, FedLENS-h,
FedLENS-lite) as comparators, adds SCPC, and evaluates both under the pre-registered amendment
[`PREREGISTRATION_A5.md`](PREREGISTRATION_A5.md).

**What SCPC does.** When a new attack type appears, a federated amortised Shapley explainer is adapted from K ∈ {1, 5, 10}
labelled windows. At each alert, SCPC queries the deployed detector on m complementary coalition pairs and returns the
posterior mean that fuses these probes with a prior (the explainer, optionally plus FedLENS's kernel correction) whose
error covariance is estimated from the support windows, under the exact efficiency constraint. FedLENS-lite is the m = 0
special case.

## Reproduce the paper (one notebook)

`notebooks/reproduce_paper.ipynb` runs the whole Study-2 pipeline on Google Colab (dataset preparation, development
stage, lock, confirmatory stage, timing, revision analyses, 10-epoch and 25-client sensitivity runs, alert rates) and
then `scripts/make_paper.py`, which regenerates **every Study-2 table, figure and in-text number** of the manuscript
from the per-run result files (`paper_outputs/paper_numbers.md`, `tables/*.csv`, `figures/fig_k.pdf`,
`figures/fig_frontier.pdf`). Nothing is typed in by hand. By default it uses the registered lock
(`configs/locked_A5_registered.json`, the file whose SHA-256 is recorded in every confirmatory result).
Study 1 (FedLENS phase II) used a separate code base and is not reproduced here.

## Amendment A7: PACE (probe-adaptive correction)
`src/fedscpc/pace.py` implements PACE: one Gaussian model whose prior mean is the open-loop FedLENS correction and
whose prior scale s(x) is an alert-specific GP uncertainty, so the number of detector probes per alert
(0 = open loop, up to 16 = closed loop) is chosen before querying under a mean budget. Hypotheses, thresholds and the
analysis are fixed in [`PREREGISTRATION_A7.md`](PREREGISTRATION_A7.md) (fresh seeds 40-44). Run
[`notebooks/fedscpc_pace.ipynb`](notebooks/fedscpc_pace.ipynb) on Colab; it also times registration and can add the
GBDT detector. Analysis: `python scripts/analyse_pace.py --results <a7 folder>`.

## Quick start (Colab)
Open [`notebooks/fedscpc_colab.ipynb`](notebooks/fedscpc_colab.ipynb) in Google Colab and run the cells top to bottom.
It mounts Google Drive, installs the package, runs the tests, prepares the three datasets, runs the development stage,
locks the configuration, runs the confirmatory stage (resumable), measures latency and produces every table and figure.

## Local installation
```bash
pip install -e ".[test]"
pytest -q                                  # 17 tests: Shapley estimators, SCPC theory checks, stats, full smoke unit
python scripts/prepare_data.py --dataset synthetic
python scripts/run_unit.py --dataset synthetic --seed 0 --detector distilled --stage smoke --profile configs/profiles/smoke.yaml
```

## Data
Download the datasets from their publishers (registration may be required) and place them on Drive:

| Dataset | Source | Config | Expected raw path (default) |
|---|---|---|---|
| Edge-IIoTset (ML file) | Ferrag et al., IEEE Access 2022; IEEE DataPort / Kaggle | `configs/datasets/edge_iiotset.yaml` | `Edge-IIoTset/ML-EdgeIIoT-dataset.csv` |
| CICIoMT2024 (Wi-Fi/MQTT CSV, train) | Canadian Institute for Cybersecurity, UNB | `configs/datasets/ciciomt2024.yaml` | `CICIoMT2024/WiFI_and_MQTT/attacks/CSV/train/` |
| CIC IIoT 2025 / DataSense (10-s windows) | Canadian Institute for Cybersecurity, UNB | `configs/datasets/cic_iiot2025.yaml` | set `adapter.raw_path` and the `*_col` fields |

For CIC IIoT 2025, run `python scripts/inspect_raw.py --path <file-or-dir>` and fill `type_col`, `run_col`,
`device_col` (and a category column or mapping) in its config. If you already have the preprocessed tables used for
FedLENS, any table with numeric feature columns plus `type`, `category`, `run`, `device` columns can be used through
the `generic` adapter.

## Workflow (pre-registered)
```bash
python scripts/prepare_data.py --dataset edge_iiotset --set adapter.raw_path=/path/ML-EdgeIIoT-dataset.csv
python scripts/run_all.py --stage dev --datasets edge_iiotset ciciomt2024 cic_iiot2025 --jobs 4
python scripts/lock.py                     # writes configs/locked_A5.json -> git commit it NOW
python scripts/run_all.py --stage confirm --datasets edge_iiotset ciciomt2024 cic_iiot2025 --jobs 4
OMP_NUM_THREADS=1 python scripts/timing_edge.py --D 61 --C 8 --out results/timing_server.json
python scripts/analyse.py --stage confirm --timing results/timing_server.json results/timing_pi.json
```
`run_all.py` skips finished units, so an interrupted Colab session resumes where it stopped.

## Expected cost
Measured here on 4 CPU threads (no GPU), default configuration, D = 61, 4 new types: about 4 minutes per unit
(dataset × seed × detector). Cost grows roughly linearly with the number of new types (Edge-IIoTset 6,
CICIoMT2024 7, CIC IIoT 2025 15). The full study is 6 development + 30 confirmatory units, i.e. roughly
4–8 CPU-hours; a Colab GPU runtime shortens the Shapley evaluations considerably. Real-data timings will differ.

## Outputs
- `results/<stage>/<dataset>/seed<S>_<detector>.json` — one record per unit: provenance (versions, git commit,
  config hash, data SHA-256), split, detector metrics, tuned hyper-parameters, every method's scores per episode
  (cosine, top-5, Spearman, relative L2, deletion/insertion), registration times, state sizes, diagnostics, end-to-end.
- `results/analysis/<stage>/` — `hypotheses.json` (P1–P5), `table_main.{csv,tex}`, `table_diagnostics.csv`,
  `table_end_to_end.csv`, `fig_frontier.{pdf,png}`, `episodes_long.csv.gz`.

## Repository map
```
src/fedscpc/      data/ (adapters, preparation, splits)  federated.py  models.py  shapley.py  explainers.py
                  corrections.py (FedLENS)  scpc.py  metrics.py  experiment.py  analysis/ (stats, hypotheses, report)
scripts/          prepare_data, inspect_raw, run_unit, run_all, lock, analyse, timing_edge
configs/          default.yaml, datasets/*.yaml, profiles/{smoke,colab_fast}.yaml, locked_A5.json (after dev)
tests/            unit and integration tests
docs/METHODS.md   component-by-component mapping to the paper, and every deviation from FedLENS
```

## Reproducibility notes
Seeds are derived per component from (dataset, seed, detector, component); splits and episodes are shared by both
detectors. A unit is bit-reproducible on the same machine and software stack; results differ slightly across
machines (as reported for FedLENS). Report the `provenance` block of the result files in the paper's supplement.

## Licence and citation
MIT (see `LICENSE`); citation metadata in `CITATION.cff`.
