# Target Encoding and Ordered Boosting: a replication and extension of CatBoost

Course project for **CS6140 Machine Learning** (Northeastern University).

This repository replicates and extends parts of Prokhorenkova et al., *CatBoost: unbiased
boosting with categorical features* (NeurIPS 2018). It implements **six target-statistic
encoders** from scratch, evaluates all of them behind a **single fixed downstream model**
(`HistGradientBoostingClassifier`), and separately uses CatBoost's own `boosting_type` switch
to isolate **ordered boosting** from ordered encoding.

The six encoders are: greedy (naive), holdout, leave-one-out, 5-fold out-of-fold
(cross-fitted), ordered with one permutation, and ordered averaged over four permutations.

Datasets: **UCI Adult**, **Amazon Employee Access**, and a **synthetic generator** with a known
mechanism, used for controlled sweeps over category rarity, unseen-level fraction and label
noise.

---

## Layout

```
configs/            frozen experiment settings (no tuning anywhere)
  smoke.yaml          tiny budgets, for checking the pipeline runs
  full.yaml           checkpoint experiments
  final_smoke.yaml    tiny budgets for the final-project scripts
  final.yaml          final-project experiments (the numbers in the report)
  noise_check.yaml    clean-validation-label noise sweep

src/te/
  data.py             Adult download + checksums + parsing; Amazon loading + checksum
  encoders.py         the six target-statistic encoders
  pipeline.py         imputation, HGB / CatBoost fitting, metrics
  synthetic.py        synthetic data generator
  experiments.py      experiment drivers shared by the scripts
  utils.py            seeding, hashing, manifest helpers

scripts/
  run_adult.py              checkpoint Adult experiment
  run_synthetic.py          checkpoint synthetic sweeps + null check
  run_catboost_ablation.py  Plain vs Ordered, max_ctr_complexity, stopping rules
  run_encoder_variants.py   all six encoders behind the same HGB
  summarize_final.py        builds the summary tables from saved CSVs
  make_plots.py             figures from saved CSVs
  compare_noise_check.py    noisy- vs clean-validation-label comparison

tests/              correctness and leakage tests (pytest)
results/<mode>/     everything a run writes (CSV, JSON, PNG, logs)
report/             report_submission.tex and its figure
run.sh              one entry point for every mode
```

---

## Requirements

Python **3.12** (developed on 3.12.16, macOS arm64, CPU only — no GPU is used or needed).

Direct dependencies are in `requirements.txt`; the full transitive pin actually executed is in
`requirements.lock.txt`.

---

## Setup

**1. Clone and enter the repository**

```bash
git clone https://github.com/samsaw777/machine_learning_project.git
cd machine_learning_project
```

**2. Create a virtual environment and install**

`run.sh` looks for an interpreter at `.venv/bin/python` by default, so putting the environment
there means you can run everything without extra flags:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.lock.txt
```

Use `requirements.txt` instead of the lock file if you want current versions rather than the
exact ones the reported numbers came from.

**3. Get the data**

Raw data is not committed. Both datasets are public and both land in `data/raw/`.

*Adult* needs no action — `src/te/data.py` downloads `adult.data`, `adult.names` and
`adult.test` from the UCI repository on first use and verifies their checksums.

*Amazon Employee Access* is fetched once through CatBoost's official downloader:

```bash
mkdir -p data/raw/amazon
.venv/bin/python -c "
from catboost.datasets import amazon
train, _ = amazon()
train.to_csv('data/raw/amazon/amazon_train.csv', index=False)
"
```

This writes the file byte-identically to the copy the results were produced from;
`src/te/data.py` asserts its SHA-256 (`c50b1194…43a7`) before using it, so a corrupted or
altered download fails loudly instead of silently changing the numbers.

---

## Running the experiments

Everything goes through `run.sh`, which runs the test suite first and then the scripts for the
chosen mode. Each mode writes to its own `results/<mode>/` directory.

```bash
chmod +x run.sh        # once, if needed
```

**Check the pipeline works** (tiny budgets, the output is not meaningful):

```bash
./run.sh final_smoke
```

**Reproduce the final-project results** — this is the mode behind every number in the report:

```bash
./run.sh final
```

**Reproduce the earlier checkpoint results:**

```bash
./run.sh smoke     # tiny budgets
./run.sh full      # full checkpoint run
```

To use an interpreter somewhere other than `.venv/bin/python`, set `PY`:

```bash
PY=/usr/local/bin/python3.12 ./run.sh final
```

### Running one piece at a time

```bash
# the six encoders behind the fixed HGB
.venv/bin/python scripts/run_encoder_variants.py --config configs/final.yaml --out results/final
.venv/bin/python scripts/run_encoder_variants.py --config configs/final.yaml --out results/final --datasets amazon

# CatBoost Plain vs Ordered, feature combinations, stopping rules
.venv/bin/python scripts/run_catboost_ablation.py --config configs/final.yaml --out results/final
.venv/bin/python scripts/run_catboost_ablation.py --config configs/final.yaml --out results/final --datasets amazon

# rebuild the summary tables and figures from whatever is already saved
.venv/bin/python scripts/summarize_final.py --results results/final
.venv/bin/python scripts/make_plots.py --results results/final
```

### Tests on their own

```bash
.venv/bin/python -m pytest -q
```

52 tests, about 1.4 seconds. They check the properties the encoders are supposed to have
rather than their outputs: that an out-of-fold held-out fold is invariant to its own labels,
that unseen categories receive the prior, that `transform()` takes no label argument, and that
the inference-time mapping differs from the training encoding.

---

## What a run writes

Inside `results/<mode>/`:

| Path | Contents |
|---|---|
| `encoder_variants/summary_mean_std_*.csv` | per-encoder means and standard deviations over seeds |
| `encoder_variants/metrics_by_seed_*.csv` | the same, unaggregated |
| `ablation/summary_mean_std_*.csv` | Plain vs Ordered, CTR complexity, stopping rules |
| `ablation/subgroups_*.csv` | metrics split by training frequency of the category |
| `*/manifest_*.json` | Python and library versions, hardware, timings, label hashes |
| `*/runs_*.json` | every individual run with its full configuration |
| `figures/*.png` | generated plots |
| `*_log.txt`, `pytest_log.txt` | stdout from each stage |
| `final_tables.md`, `final_evidence.md` | generated summary tables (written by `summarize_final.py`) |

`final_tables.md` and `final_evidence.md` are build artifacts, not sources — they are
regenerated by `summarize_final.py` and are not committed.

---

## Reproducibility notes

* **Seeds** are 42, 43 and 44. Reported figures are means across the three; `±` is the
  run-to-run standard deviation, not a confidence interval.
* **No tuning anywhere.** Hyperparameters were frozen before any test-set evaluation and are
  recorded in the configs: HGB at 300 iterations, learning rate 0.05, 31 leaves; CatBoost at
  1000 iterations, learning rate 0.05, depth 6, `od_wait` 50.
* **Encoders** use prior weight `a = 10`, with the prior `p` evaluated both at 0.5 and at the
  training base rate.
* **Label-noise audit.** Every method in a given (dataset, noise level, seed) receives
  byte-identical label vectors; each run records a SHA-256 of `y_train` and `y_val` and asserts
  all methods share it. Look for `label audit: passed` in the logs.
* **Splits.** Adult uses the official UCI test file, with an 80/20 train/validation split of
  the training file. Amazon uses a fixed stratified 20% test split with split seed 2018.
* **Run time.** The whole `final` suite takes roughly 20 minutes on an Apple M5 (10 logical
  CPUs, 16 GB RAM, no GPU) and peaks under 0.7 GB of memory.

---

## The report

`report/report_submission.tex` is the submitted write-up, with `report/plain_vs_ordered.png`
as its only figure. `report/CatBoost_Final_Project_Report.pdf` is the compiled version, if you
would rather just read it. It compiles with pdfLaTeX; run it **twice** so the `longtable`
column widths and the appendix cross-references settle.

```bash
cd report && pdflatex report_submission.tex && pdflatex report_submission.tex
```

---

## A note on scope

CatBoost is used two different ways in this project, and the distinction matters when reading
the results. Comparing CatBoost's **Plain and Ordered** modes with the encoding settings held
fixed is a controlled comparison and isolates the boosting scheme. Comparing **CatBoost as a
whole** against a HistGradientBoosting pipeline is not: the two differ in tree structure,
bootstrap scheme and regularization as well as in encoding and boosting, so that comparison is
a system-level reference point and no single component can be credited for the gap.
