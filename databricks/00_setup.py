# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Setup — catalog, schemas, landing volume, ops tables
# MAGIC
# MAGIC Run once. Creates the Unity Catalog layout used by the medallion notebooks:
# MAGIC
# MAGIC | Object | Purpose |
# MAGIC |---|---|
# MAGIC | `home_credit.raw.landing` (volume) | Kaggle Parquet files exactly as downloaded |
# MAGIC | `home_credit.bronze.*` | Append-only, content-addressed snapshots |
# MAGIC | `home_credit.silver.*` | Validated, typed source tables (one per source) |
# MAGIC | `home_credit.gold.application_features` | One row per `case_id`, model-ready |
# MAGIC | `home_credit.ops.*` | Snapshot log, data manifests, pipeline run history |

# COMMAND ----------

dbutils.widgets.text("catalog", "home_credit")
import re

CATALOG = dbutils.widgets.get("catalog")
if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", CATALOG):
    raise ValueError("Catalog must be a simple SQL identifier")

# COMMAND ----------

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
for schema, comment in [
    ("raw", "Landing zone for source files"),
    ("bronze", "Immutable source snapshots"),
    ("silver", "Validated and typed source tables"),
    ("gold", "Application-level features"),
    ("ops", "Pipeline metadata: snapshots, manifests, runs"),
]:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{schema} COMMENT '{comment}'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.raw.landing")

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.ops.bronze_snapshots (
  source STRING, snapshot_id STRING, files ARRAY<STRING>, sha256 ARRAY<STRING>,
  rows BIGINT, ingested_at TIMESTAMP, run_id STRING)
""")
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.ops.manifests (
  data_version STRING, feature_version STRING, created_at TIMESTAMP,
  sources_json STRING, quality_warnings ARRAY<STRING>, synthetic BOOLEAN, run_id STRING)
""")
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.ops.pipeline_runs (
  run_id STRING, layer STRING, status STRING, started_at TIMESTAMP, finished_at TIMESTAMP,
  duration_seconds DOUBLE, rows BIGINT, error STRING)
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.ops.bronze_runs (
  run_id STRING, config_hash STRING, snapshots_json STRING, created_at TIMESTAMP)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC Next: upload the six Kaggle files listed in `docs/data-dictionary.md` to
# MAGIC `/Volumes/home_credit/raw/landing/parquet_files/train/`, keeping that folder layout.

# COMMAND ----------

display(spark.sql(f"SHOW SCHEMAS IN {CATALOG}"))
