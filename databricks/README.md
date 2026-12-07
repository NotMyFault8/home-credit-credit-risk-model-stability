# Databricks medallion pipeline (PySpark + Delta Lake)

A PySpark port of the Bronze → Silver → Gold layer in `src/home_credit/data.py`, writing Delta tables in Unity Catalog. Modeling, calibration and monitoring stay in the existing Python package and read the Gold table.

```mermaid
flowchart LR
  V["/Volumes/hc_credit/raw/landing<br/>Kaggle Parquet"] --> B["bronze.&lt;source&gt;<br/>append-only snapshots"]
  B --> S["silver.&lt;source&gt;<br/>contract-checked, typed"]
  S --> G["gold.application_features<br/>1 row per case_id"]
  B & S & G --> O["ops.bronze_runs · ops.bronze_snapshots · ops.manifests · ops.pipeline_runs"]
```

| Layer | Local (pandas/Polars) | Databricks |
|---|---|---|
| Bronze | file copies under `data/bronze/<source>/<sha>` | `bronze.<source>` Delta, appended per snapshot, `_snapshot_id` / `_source_file` / `_ingested_at` |
| Silver | `silver/<source>.parquet`, atomic file replace | `silver.<source>` Delta overwrite + `NOT NULL` keys + `CHECK (target IN (0,1))` |
| Gold | `gold.parquet` + DuckDB grain check | `gold.application_features`, liquid-clustered by `WEEK_NUM`, SQL grain check, version tags in table properties |
| Run log | `runs/*.json` | `ops.pipeline_runs` |

## Files

| File | What it does |
|---|---|
| `hc_lakehouse.py` | All transformation and validation logic (no Delta I/O), unit-tested locally |
| `00_setup.py` | Catalog, schemas, landing volume, ops tables |
| `01_bronze.py` | Hash files → skip known snapshots → append new ones |
| `02_silver.py` | Contract checks, schema-drift guard, manifest, Silver tables |
| `03_gold.py` | Aggregations, joins, Gold table |
| `04_parity_check.py` | Compares Spark Gold with the local pandas Gold |
| `export_reference.py` | Local script that exports the reference sample for the parity check |
| `../databricks.yml` | Asset Bundle: three-task job on serverless compute |
| `../tests/test_spark_parity.py` | Spark Gold == pandas Gold on synthetic data (`pip install pyspark`) |

## Run it

1. In Databricks: **Workspace → Create → Git folder** and paste this repository's URL.
2. Open `databricks/00_setup.py`, attach serverless compute, **Run all**. The notebook environment must include PyYAML; if absent, install `pyyaml` in that environment before running Bronze.
3. Upload the six Kaggle files from `docs/data-dictionary.md` to `/Volumes/hc_credit/raw/landing/parquet_files/train/`.
4. Run `01_bronze`; copy its printed `run_id` into the `run_id` widget of `02_silver` and `03_gold`, then run those notebooks in order. A blank run ID is rejected. Each new Bronze execution needs a new run ID. The bundle passes one shared ID automatically.
5. Optional: run `export_reference.py` locally, upload the output to `/Volumes/hc_credit/raw/landing/reference/`, run `04_parity_check`.
6. Optional: `databricks bundle deploy && databricks bundle run medallion` to run the three layers as one job.

The default catalog is `hc_credit`. In the validated Free Edition workspace, `home_credit` is rejected with a user home catalog naming conflict. For a custom catalog, set the same `catalog` parameter in every notebook and pass `--var catalog=<name>` when deploying the bundle. Replace `hc_credit` in the upload paths in this guide with that name.

Run one writer at a time per catalog (including manual runs). The bundle limits its own concurrency to one, but cannot exclude manual writers.

Each successful Bronze run records its exact source snapshot map and configuration hash, even when every snapshot already exists. Silver reads only that map. Gold reads only sources and Delta versions recorded in the selected run's successful Silver manifest. An absent optional source cannot reappear from an older Silver table. Replaying A after B explicitly selects A, without using ingestion time.

Writes are atomic per Delta table, not across the entire pipeline. A failed Silver run does not publish a manifest, so Gold cannot consume that run. Retain the recorded Delta versions for replay; VACUUM may make old versions unavailable. Bronze records its source projection contract as a table property. Reusing a snapshot with a changed or unrecorded projection fails explicitly and requires a reviewed new table version; this includes switching from selected columns to all columns. Silver also projects and validates the requested columns.

Run `00_setup` again after upgrading to create `ops.bronze_runs`. Old unpinned runs are intentionally not accepted; run Bronze and Silver with a fresh shared ID. Configuration must match across all three layers. The catalog widget also determines the default landing volume path.

Parquet timestamp columns must use Spark-supported millisecond or microsecond precision. The reference exporter writes microseconds; arbitrary pandas exports with nanosecond Parquet timestamps are not supported by the pinned local Spark version.

Local verification requires Java 17 and `pip install -e '.[dev,spark]'`. PySpark is pinned to 3.5.3 for the local test environment; Databricks supplies its own Spark runtime. Set `JAVA_HOME` to the Java 17 home and `SPARK_LOCAL_IP=127.0.0.1`, then run `pytest -q`. Spark tests cover projection changes, NaNs, and positive/negative sub-day intervals. A skipped Spark module is not a successful migration validation.

Before production use, run the notebooks and bundle in the target Databricks workspace, including source removal, A→B→A replay, a failed Silver run, and the real-data parity notebook. Local transformation tests do not exercise Unity Catalog, serverless permissions, or Delta table transactions.

## Using Gold for training

```python
import sys

sys.path.insert(0, "/Workspace/<path-to-repo>/databricks")
import hc_lakehouse as hl

gold = hl.to_training_frame(spark.table("hc_credit.gold.application_features"))
# gold now has the same columns and dtypes as artifacts/competition/data/gold.parquet
```
