# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Silver — data contract and typing
# MAGIC
# MAGIC Reads one Bronze snapshot per source and enforces the same contract as `home_credit.data.ingest`:
# MAGIC non-null unique grain keys, no outcome/time fields in history tables, parseable dates,
# MAGIC binary target, no orphan `case_id`. Any violation stops the run **before** a table is written.
# MAGIC Schema changes against the last manifest fail; >50% row swings are recorded as warnings.
# MAGIC
# MAGIC Tables are replaced with Delta `overwrite` (atomic per table, previous versions kept for time travel).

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
started = time.time()
# Manual and Job runs use the same durable, explicitly selected input record.
records = spark.table(f"{CATALOG}.ops.bronze_runs").filter(F.col("run_id") == RUN_ID).collect()
if len(records) != 1:
    raise hl.DataQualityError("Expected exactly one successful Bronze record for run_id")
hl.validate_config(cfg, records[0].config_hash)
pinned = hl.source_plan(cfg, json.loads(records[0].snapshots_json))

# COMMAND ----------


def bronze_snapshot(name, spec):
    table = f"{CATALOG}.bronze.{name}"
    if name not in pinned:
        return None
    if not spark.catalog.tableExists(table):
        raise hl.DataQualityError(f"Missing pinned Bronze table: {name}")
    return spark.table(table).filter(F.col("_snapshot_id") == pinned[name])


def add_constraints(table, spec, name):
    for key in spec["keys"]:
        spark.sql(f"ALTER TABLE {table} ALTER COLUMN {key} SET NOT NULL")
    if name == "base" and "target" in spark.table(table).columns:
        props = {r.key for r in spark.sql(f"SHOW TBLPROPERTIES {table}").collect()}
        if "delta.constraints.target_binary" not in props:
            spark.sql(f"ALTER TABLE {table} ADD CONSTRAINT target_binary CHECK (target IN (0, 1))")


tables, summaries, error, rows = {}, {}, None, 0
try:
    modulus = cfg.get("case_modulus", 1)
    for name, spec in cfg["tables"].items():
        bronze = bronze_snapshot(name, spec)
        if bronze is None:
            continue
        snap = pinned[name]
        files = sorted(r[0] for r in bronze.select("_source_file").distinct().collect())
        frame = hl.standardize(bronze, name, spec, modulus)
        tables[name] = frame
        summaries[name] = {
            "snapshot": snap,
            "files": files,
            "rows": frame.count(),
            "schema": hl.schema_dict(frame),
            "case_modulus": modulus,
        }
    if "base" not in tables:
        raise hl.DataQualityError("A base table is required")
    hl.check_base(tables["base"])
    for name, frame in tables.items():
        hl.check_orphans(name, frame, tables["base"])

    previous = (
        spark.table(f"{CATALOG}.ops.manifests").orderBy(F.desc("created_at")).limit(1).collect()
    )
    warnings = hl.drift_warnings(
        json.loads(previous[0].sources_json).get("sources", {}) if previous else {}, summaries
    )

    # All checks passed — only now write Silver.
    for name, frame in tables.items():
        table = f"{CATALOG}.silver.{name}"
        frame.write.mode("overwrite").saveAsTable(table)
        add_constraints(table, cfg["tables"][name], name)
        summaries[name]["delta_version"] = int(
            spark.sql(f"DESCRIBE HISTORY {table}").orderBy(F.desc("version")).first().version
        )
        rows += summaries[name]["rows"]

    version = hl.data_version(summaries)
    spark.createDataFrame(
        [
            (
                version,
                hl.FEATURE_VERSION,
                json.dumps(
                    {"config_hash": hl.config_fingerprint(cfg), "sources": summaries},
                    sort_keys=True,
                ),
                warnings,
                bool(cfg.get("synthetic", False)),
                RUN_ID,
            )
        ],
        "data_version string, feature_version string, sources_json string, "
        "quality_warnings array<string>, synthetic boolean, run_id string",
    ).withColumn("created_at", F.current_timestamp()).select(
        "data_version",
        "feature_version",
        "created_at",
        "sources_json",
        "quality_warnings",
        "synthetic",
        "run_id",
    ).write.mode("append").saveAsTable(f"{CATALOG}.ops.manifests")
    dbutils.jobs.taskValues.set(key="data_version", value=version)
    print(f"data_version={version}; warnings={warnings}")
except Exception as exc:
    error = str(exc)
    raise
finally:
    spark.createDataFrame(
        [(RUN_ID, "silver", "failed" if error else "success", time.time() - started, rows, error)],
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

display(
    spark.createDataFrame(
        [(n, s["rows"], s["snapshot"]) for n, s in summaries.items()],
        "source string, rows bigint, snapshot string",
    )
)
