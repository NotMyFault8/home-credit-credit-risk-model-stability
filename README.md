# Home Credit Risk & Stability Platform

[![CI](https://github.com/NotMyFault8/home-credit-credit-risk-model-stability/actions/workflows/ci.yml/badge.svg)](https://github.com/NotMyFault8/home-credit-credit-risk-model-stability/actions/workflows/ci.yml)

A reproducible data engineering and machine learning project for **credit-risk prediction across time**. It turns multi-grain Parquet sources into one row per application, evaluates models on later weeks, serves versioned scores, and produces risk, stability, data-quality, and run-health reports.

Built around the [Home Credit — Credit Risk Model Stability competition](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability). This is a historical-data engineering prototype, not a lending decision system.

![Real-data holdout results](reports/model-stability.png)

## Start here

| I want to… | Open |
|---|---|
| Run a complete example in minutes | [Quick start](#quick-start) |
| Understand the design | [Architecture](docs/architecture.md) |
| Inspect measured results and limitations | [Results](reports/RESULTS.md) · [Validation report](reports/MODEL_VALIDATION_REPORT.md) · [Model card](docs/model-card.md) |
| Read the generated charts and metric tables | [Reporting guide](reports/REPORTING.md) |
| See approval rate and bad rate at score cutoffs | [Cutoff table](reports/competition/cutoff_table.md) · [Section below](#score-cutoff-table) |
| Run the Spark / Delta data pipeline | [Databricks guide](databricks/README.md) |
| Reproduce the automated checks | [Verification](#verification) |
| Use the competition data | [Data guide](docs/data-dictionary.md) |
| Recover a run or roll back models | [Runbook](docs/runbook.md) |
| Review what was verified | [Acceptance evidence](docs/acceptance.md) |

## Quick start

Python 3.10+; CI uses Python 3.11. On macOS, LightGBM may need `brew install libomp`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
home-credit demo --output artifacts/demo
python scripts/verify_release.py artifacts/demo
pytest -q
```

The demo creates 3,200 **fictional** applications across 32 weeks, ingests four sources, builds features, compares logistic regression and LightGBM, evaluates a later final period, activates a full/internal model pair, and writes monitoring tables. No Kaggle account is needed for the demo. The release verification script checks API/batch parity, external-source fallback, incremental rebuilds, version rollback, and failed-run logging.

```bash
# Train with locally downloaded competition data:
home-credit run --config configs/kaggle.yaml --output artifacts/competition

# Score application-level features using the same preprocessing as training:
home-credit score --input artifacts/competition/data/gold.parquet \
  --registry artifacts/competition/registry --output artifacts/scores.parquet

# Start the local scoring API; interactive contract at /docs:
HOME_CREDIT_REGISTRY=artifacts/competition/registry \
  uvicorn home_credit.api:app --host 127.0.0.1 --port 8000
```

## What the project implements

- **Data engineering:** content-addressed Bronze snapshots, explicit table grains, orphan and duplicate checks, projected Parquet reads, Silver normalization, parent-balanced depth-two aggregation, and Gold uniqueness checks in Python and DuckDB.
- **Spark / Delta implementation:** PySpark transformations, Unity Catalog schemas and landing volume, Delta source snapshots, durable run input records, version-pinned Silver manifests, and a Gold feature table. A three-task Databricks Asset Bundle defines Bronze → Silver → Gold execution.
- **Model engineering:** train-only imputation and encoding, three expanding temporal folds, baseline/LightGBM comparison, retrospective final four-week evaluation, weekly AUC/Gini/Brier/log loss/ECE, confidence intervals, the original stability metric, and versioned bundles.
- **Probability calibration:** development temporal out-of-fold predictions compare raw, Platt/sigmoid, and isotonic methods. Full/Internal calibrators are selected and version-bound separately; legacy `score` remains raw while `raw_score` and `calibrated_score` are explicit.
- **Robustness and monitoring:** development-frozen segments, small-sample non-estimable states, numeric/categorical feature PSI, missingness/source coverage, raw/calibrated score drift, traceable example alerts, and simulated label maturity.
- **Operations:** batch/API score parity, separately evaluated internal-source fallback, explicit model activation and rollback, week-scoped backfill, and run manifests.
- **Reporting:** reproducible aggregate CSVs, a generated validation report, Python charts, and the packaged Tableau workbook, alongside Docker and GitHub Actions checks.

```mermaid
flowchart TD
  subgraph Data["Data preparation: local Python or PySpark"]
    A["Parquet sources"] --> B["Bronze snapshots"]
    B --> C["Silver quality checks"]
    C --> D["Gold application features"]
  end
  D --> E["Temporal model and calibrator selection"]
  E --> F["Versioned full / internal model pair"]
  F --> G["Batch / FastAPI scoring"]
  F --> H["Retrospective evaluation and monitoring"]
  H --> I["Aggregate CSVs, reports and charts"]
```

## Recorded real-data results

The archived validation-extension run processes **1,526,659 applications** across weeks 0–91. Its final evaluation covers **52,611 applications in weeks 88–91**, using the curated source columns in [the competition configuration](configs/kaggle.yaml).

| Model mode | ROC AUC | Gini | Stability score |
|---|---:|---:|---:|
| Full sources | 0.767139 | 0.534277 | 0.521721 |
| Internal sources, excluding configured external bureau features | 0.764634 | 0.529267 | 0.516981 |

These are recorded **raw-score, retrospective holdout** metrics from the local Python pipeline. Model and calibrator selection use development periods. See the [dataset summary](reports/competition-extension/dataset-summary.json), [evaluation JSON](reports/competition-extension/evaluation.json), and [validation report](reports/competition-extension/MODEL_VALIDATION_REPORT.md) for sample definitions, calibration comparisons, and segment results.

### Score cutoff table

The [cutoff table](reports/competition/cutoff_table.md) ([CSV](reports/competition/cutoff_table.csv)) lists approval rate and bad rate at fixed score thresholds for both model modes. It approves an application when its score is at or below the cutoff, and reports bad rate as the observed default rate among approved applications. It uses the October 24 run's raw, uncalibrated scores on the Week 88–91 holdout.

| Full-source cutoff | Approval rate | Bad rate |
|---:|---:|---:|
| ≤ 0.01 | 11.14% | 0.31% |
| ≤ 0.02 | 56.10% | 0.76% |
| ≤ 0.03 | 71.91% | 1.06% |
| ≤ 0.05 | 87.13% | 1.42% |
| ≤ 1 (approve all) | 100.00% | 2.27% |

At a 0.03 cutoff, approving 72% of applications halves the bad rate (2.27% → 1.06%) and rejects 66% of defaults.

These are descriptive retrospective figures, not a recommended lending policy. Regenerate them with:

```bash
python scripts/cutoff_table.py artifacts/competition/predictions.parquet reports/competition
```

## Databricks run on the competition data

![Rows by layer in Databricks run 631de2e0c382](reports/databricks-medallion-rows.svg)

The five Kaggle training sources were uploaded to the landing volume and the notebooks were run in order on Databricks Free Edition serverless compute, catalog `hc_credit`. Silver and Gold read the snapshots pinned by Bronze run `631de2e0c382`.

| Notebook | Recorded result |
|---|---|
| `01_bronze` | Five source snapshots appended, 20,188,587 rows in total |
| `02_silver` | Key, orphan and target checks passed; every source kept its Bronze row count; manifest recorded with data version `640fc3d8661422ac` |
| `03_gold` | `hc_credit.gold.application_features`: 1,526,659 applications × 40 columns, one row per `case_id` |
| `04_parity_check` | `case_id % 20 == 0` sample of 76,333 rows: same columns and values as the local pandas Gold |

The Spark Gold table orders 35 of its 40 columns differently from the local pandas Gold. Scoring selects features by name, so the parity check aligns column order before comparing values; missing or extra columns still fail the check.

## Verification

The [verified CI run](https://github.com/NotMyFault8/home-credit-credit-risk-model-stability/actions/runs/47922815120) at commit `fef500a` passed the following checks:

| Check | Verified result |
|---|---|
| Automated tests | 33 tests passed, including the Spark test module |
| Code quality | Ruff checks passed for application code, tests, scripts, and Spark helper modules |
| Spark / pandas parity | Matching synthetic Gold features, depth-two parent weighting, timestamp intervals, projections, and null/NaN handling |
| Run-lineage contracts | Explicit snapshot selection, configuration mismatch rejection, and exclusion of absent optional sources |
| Synthetic workflow | Ingestion, feature engineering, training, calibration, evaluation, and report generation completed |
| Release verification | API/batch parity, fallback parity, incremental/full equivalence, distinct-version rollback, and audited failure passed |
| Docker | Image build and the synthetic workflow inside the container passed |

Separately, `00_setup` through `04_parity_check` completed on Databricks Free Edition serverless compute with catalog `hc_credit`; see [Databricks run on the competition data](#databricks-run-on-the-competition-data).

To reproduce the full local suite, install **Java 17** and the Spark extra:

```bash
pip install -e '.[dev,spark]'
# Set JAVA_HOME to your Java 17 installation before running Spark.
SPARK_LOCAL_IP=127.0.0.1 pytest -q
ruff check src tests scripts databricks/hc_lakehouse.py \
  databricks/hc_contracts.py databricks/export_reference.py
```

The Spark extra pins PySpark to **3.5.3**. Installing only `.[dev]` supports the Python demo and non-Spark checks; install `.[dev,spark]` for the full suite. CI provisions Java 17, checks the PySpark version, runs the tests and release verification, and exports synthetic evaluation artifacts.

```bash
docker build -t home-credit .
docker run --rm home-credit home-credit demo --output /tmp/demo
```

## Databricks workflow

Import this repository as a Databricks Git folder. The notebooks implement the following sequence:

| Notebook | Purpose |
|---|---|
| `00_setup` | Create catalog, schemas, landing volume, and metadata tables |
| `01_bronze` | Hash source files, write or reuse snapshots, and record a successful run ID |
| `02_silver` | Read that run's snapshots, enforce data contracts, and record Delta table versions |
| `03_gold` | Read the recorded Silver versions and build one feature row per application |
| `04_parity_check` | Compare a Spark Gold sample with an exported local pandas reference |

The default catalog is **`hc_credit`**. Set the same catalog in every notebook; the setup validation used `hc_validation`. The name `home_credit` produced a user-home catalog naming conflict in that workspace. Upload paths follow `/Volumes/<catalog>/raw/landing/`.

For manual execution, pass the successful Bronze `run_id` to both Silver and Gold. The bundle supplies one shared job run ID. Gold uses only the source list and Delta versions in the selected manifest. Run one writer at a time per catalog and retain the Delta versions needed for replay.

See the [Databricks guide](databricks/README.md) for source-file layout, notebook parameters, and bundle commands. When using a custom catalog, also set the parity notebook's `reference_path` to the corresponding volume location.

## Repository map

```text
src/home_credit/     Pipeline, features, training, API, monitoring, CLI
configs/             Explicit competition source and feature selection
databricks/          Setup, Bronze/Silver/Gold notebooks, parity check and Spark helpers
databricks.yml       Serverless three-task Databricks Asset Bundle
scripts/             Report generation and verification evidence
tests/               Data, temporal validation, calibration, API, recovery and Spark parity tests
reports/             Results, charts, aggregate CSV summaries and reporting guide
docs/                Architecture, data contract, model card and runbook
.github/workflows/   Continuous integration
```

Raw data, per-application predictions, serialized models, credentials, and runtime artifacts are excluded from Git. Download competition data separately using the [data guide](docs/data-dictionary.md). Committed reports distinguish synthetic demonstrations from real-data aggregate results.

## Reproducibility and scope

The real-data configuration uses all application rows and a curated feature subset, rather than every available competition column. Data hashes, selected schemas, feature version, source-code fingerprint, parameters, seed, and model versions are recorded. `requirements-lock.txt` records the tested local environment; use the package version ranges for cross-platform installation.

Date availability and label maturity cannot be proven from these historical tables. The two-week label delay is a demonstration assumption. Category histories use distinct counts; date intervals use decision date only when date columns are explicitly selected. The final four weeks are not used to pick a model or calibrator. They have already been inspected and reported, so new results on those weeks are explicitly called retrospective evaluation rather than a newly untouched independent test. Undefined or undersized weeks make relevant metrics unavailable rather than silently disappearing.

Local model activation is an engineering gate (valid evaluation and compatible artifacts), not an automatic approval for real lending. No leaderboard rank, financial benefit, fairness certification, or production deployment is claimed.
