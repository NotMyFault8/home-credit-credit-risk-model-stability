# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Bronze — content-addressed snapshots
# MAGIC
# MAGIC For every source in `configs/kaggle.yaml`:
# MAGIC 1. SHA-256 each file in the landing volume and derive a snapshot ID (same algorithm as the local pipeline).
# MAGIC 2. If that snapshot has a complete ingestion record, validate and reuse it; record a new run input map.
# MAGIC 3. Otherwise read the configured columns unchanged, tag rows with `_snapshot_id`, `_source_file`,
# MAGIC    `_ingested_at`, and **append**. Older snapshots stay queryable, so Bronze is the replayable history.

# COMMAND ----------

dbutils.widgets.text("catalog", "home_credit")
dbutils.widgets.text("config_path", "../configs/kaggle.yaml")
dbutils.widgets.text("data_root", "")
dbutils.widgets.text("run_id", "")

# COMMAND ----------

import json
import os
import sys
import time
import uuid

sys.path.insert(0, os.getcwd())
import hc_lakehouse as hl
from pyspark.sql import functions as F

CATALOG = hl.identifier(dbutils.widgets.get("catalog"))
spark.conf.set("spark.sql.session.timeZone", "UTC")
RUN_ID = dbutils.widgets.get("run_id") or uuid.uuid4().hex[:12]
cfg = hl.load_config(dbutils.widgets.get("config_path"))
started = time.time()

# COMMAND ----------


def snapshot_exists(table, name, snap, spec):
    logged = (
        spark.table(f"{CATALOG}.ops.bronze_snapshots")
        .filter((F.col("source") == name) & (F.col("snapshot_id") == snap))
        .orderBy(F.desc("ingested_at"))
        .first()
    )
    if logged is None or not spark.catalog.tableExists(table):
        return False
    expected_projection = hl.config_fingerprint(
        {"keys": spec["keys"], "columns": spec.get("columns") or None}
    )
    properties = {row.key: row.value for row in spark.sql(f"SHOW TBLPROPERTIES {table}").collect()}
    if properties.get("home_credit.projection_hash") != expected_projection:
        raise hl.DataQualityError(
            f"{name}: Bronze projection changed or is unrecorded; use a reviewed new table version"
        )
    frame = spark.table(table).filter(F.col("_snapshot_id") == snap)
    wanted = set(spec["keys"] + spec.get("columns", []))
    if not wanted <= set(frame.columns):
        raise hl.DataQualityError(
            f"{name}: saved snapshot lacks configured columns; use a reviewed new table version"
        )
    if frame.count() != logged.rows:
        raise hl.DataQualityError(f"{name}: snapshot row count differs from its ingestion record")
    return True


snapshots, total_rows, error = {}, 0, None
try:
    if spark.table(f"{CATALOG}.ops.bronze_runs").filter(F.col("run_id") == RUN_ID).limit(1).count():
        raise hl.DataQualityError("run_id already completed; use a new run_id")
    root = dbutils.widgets.get("data_root") or f"/Volumes/{CATALOG}/raw/landing"
    sources = hl.resolve_sources(cfg, root)
    for name, paths in sources.items():
        spec = cfg["tables"][name]
        hashes = [hl.file_sha256(p) for p in paths]
        snap = hl.snapshot_id(hashes)
        snapshots[name] = snap
        table = f"{CATALOG}.bronze.{name}"
        if snapshot_exists(table, name, snap, spec):
            print(f"{name}: snapshot {snap} already in Bronze — skipped")
            continue
        frame = (
            hl.read_source(spark, paths, spec)
            .withColumn("_snapshot_id", F.lit(snap))
            .withColumn("_ingested_at", F.current_timestamp())
        )
        if spark.catalog.tableExists(table):
            if hl.schema_dict(spark.table(table)) != hl.schema_dict(frame):
                raise hl.DataQualityError(
                    f"{name}: Bronze schema changed; review and write to a new table version"
                )
        # Replacing only this content ID also recovers a crash before snapshot logging.
        frame.write.format("delta").mode("overwrite").option(
            "replaceWhere", f"_snapshot_id = '{snap}'"
        ).saveAsTable(table)
        projection = hl.config_fingerprint(
            {"keys": spec["keys"], "columns": spec.get("columns") or None}
        )
        spark.sql(
            f"ALTER TABLE {table} SET TBLPROPERTIES ('home_credit.projection_hash' = '{projection}')"
        )
        rows = spark.table(table).filter(F.col("_snapshot_id") == snap).count()
        total_rows += rows
        spark.createDataFrame(
            [(name, snap, [os.path.basename(p) for p in paths], hashes, rows, RUN_ID)],
            "source string, snapshot_id string, files array<string>, sha256 array<string>, "
            "rows bigint, run_id string",
        ).withColumn("ingested_at", F.current_timestamp()).select(
            "source", "snapshot_id", "files", "sha256", "rows", "ingested_at", "run_id"
        ).write.mode("append").saveAsTable(f"{CATALOG}.ops.bronze_snapshots")
        print(f"{name}: appended snapshot {snap} ({rows:,} rows)")
    spark.createDataFrame(
        [(RUN_ID, hl.config_fingerprint(cfg), json.dumps(snapshots, sort_keys=True))],
        "run_id string, config_hash string, snapshots_json string",
    ).withColumn("created_at", F.current_timestamp()).write.mode("append").saveAsTable(
        f"{CATALOG}.ops.bronze_runs"
    )
    print(f"Successful Bronze run_id={RUN_ID}; use this ID for Silver and Gold")
except Exception as exc:
    error = str(exc)
    raise
finally:
    spark.createDataFrame(
        [
            (
                RUN_ID,
                "bronze",
                "failed" if error else "success",
                time.time() - started,
                total_rows,
                error,
            )
        ],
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

# Optional task output; Silver reads the durable bronze_runs record for RUN_ID.
dbutils.jobs.taskValues.set(key="snapshots", value=snapshots)
print(json.dumps(snapshots, indent=2))

# COMMAND ----------

display(spark.table(f"{CATALOG}.ops.bronze_snapshots").orderBy(F.desc("ingested_at")))
