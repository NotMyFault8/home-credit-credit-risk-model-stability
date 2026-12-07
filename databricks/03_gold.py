# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Gold — one row per application
# MAGIC
# MAGIC PySpark port of `home_credit.data.build_features`:
# MAGIC - depth 1 (`person`, `bureau`): mean/min/max for numbers, distinct counts for categories, record count;
# MAGIC - depth 2 (`previous`, ~14M rows): aggregate within each `(case_id, num_group1)` parent first,
# MAGIC   then average the parents so each prior application has equal weight;
# MAGIC - left-join everything onto `base`, add `<source>__available` flags, convert dates to days before decision.
# MAGIC
# MAGIC The table is liquid-clustered by `WEEK_NUM`, because every downstream read (temporal folds,
# MAGIC weekly monitoring) filters by week.

# COMMAND ----------

dbutils.widgets.text("catalog", "home_credit")
dbutils.widgets.text("config_path", "../configs/kaggle.yaml")
dbutils.widgets.text("run_id", "")

# COMMAND ----------

import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import hc_lakehouse as hl
from pyspark.sql import functions as F

CATALOG = hl.identifier(dbutils.widgets.get("catalog"))
spark.conf.set("spark.sql.session.timeZone", "UTC")
RUN_ID = hl.require_run_id(dbutils.widgets.get("run_id"))
cfg = hl.load_config(dbutils.widgets.get("config_path"))
GOLD = f"{CATALOG}.gold.application_features"
started = time.time()

# COMMAND ----------

error, rows = None, 0
try:
    manifest = (
        spark.table(f"{CATALOG}.ops.manifests")
        .filter(F.col("run_id") == RUN_ID)
        .orderBy(F.desc("created_at"))
        .first()
    )
    if manifest is None:
        raise hl.DataQualityError("No successful Silver manifest for this run_id")
    payload = json.loads(manifest.sources_json)
    hl.validate_config(cfg, payload["config_hash"])
    sources = hl.source_plan(cfg, payload["sources"], require_versions=True)
    tables = {
        name: spark.read.option("versionAsOf", item["delta_version"]).table(
            f"{CATALOG}.silver.{name}"
        )
        for name, item in sources.items()
    }
    gold = hl.build_gold(cfg, tables)
    rows = hl.check_gold(gold, tables["base"])

    gold.createOrReplaceTempView("gold_candidate")
    spark.sql(
        f"CREATE OR REPLACE TABLE {GOLD} CLUSTER BY (WEEK_NUM) AS SELECT * FROM gold_candidate"
    )

    # Independent SQL check on the written table (the local pipeline does this with DuckDB).
    n, ids = spark.sql(f"SELECT count(*), count(DISTINCT case_id) FROM {GOLD}").first()
    assert n == ids == rows, "SQL gold grain validation failed"

    spark.sql(f"""
      ALTER TABLE {GOLD} SET TBLPROPERTIES (
        'home_credit.data_version' = '{manifest.data_version}',
        'home_credit.feature_version' = '{hl.FEATURE_VERSION}',
        'home_credit.run_id' = '{RUN_ID}')
    """)
    spark.sql(f"COMMENT ON TABLE {GOLD} IS 'One row per case_id. Built by databricks/03_gold.py.'")
    print(f"{GOLD}: {rows:,} applications, {len(gold.columns)} columns")
except Exception as exc:
    error = str(exc)
    raise
finally:
    spark.createDataFrame(
        [(RUN_ID, "gold", "failed" if error else "success", time.time() - started, rows, error)],
        "run_id string, layer string, status string, duration_seconds double, rows bigint, error string",
    ).select(
        "run_id",
        "layer",
        "status",
        F.timestamp_seconds(F.lit(started)).alias("started_at"),
        F.current_timestamp().alias("finished_at"),
        "duration_seconds",
        "rows",
        "error",
    ).write.mode("append").saveAsTable(f"{CATALOG}.ops.pipeline_runs")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Quick look

# COMMAND ----------

summary = spark.table(GOLD)
metrics = [F.count("*").alias("applications")]
if "target" in summary.columns:
    metrics.append(F.avg("target").alias("default_rate"))
for source in ("previous", "bureau"):
    column = f"{source}__available"
    if column in summary.columns:
        metrics.append(F.avg(column).alias(f"has_{source}"))
display(summary.groupBy("WEEK_NUM").agg(*metrics).orderBy("WEEK_NUM"))

# COMMAND ----------

display(
    spark.sql(f"DESCRIBE HISTORY {GOLD}").select(
        "version", "timestamp", "operation", "operationMetrics"
    )
)
