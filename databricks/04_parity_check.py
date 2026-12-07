# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 · Parity check — Spark Gold vs local pandas Gold
# MAGIC
# MAGIC Proves the migration did not change the features. Locally, export a sample of your existing
# MAGIC `artifacts/competition/data/gold.parquet`:
# MAGIC
# MAGIC ```bash
# MAGIC python databricks/export_reference.py artifacts/competition/data/gold.parquet \
# MAGIC   gold_reference_sample.parquet --modulus 20
# MAGIC ```
# MAGIC
# MAGIC Upload it to `/Volumes/hc_credit/raw/landing/reference/`, then run this notebook.
# MAGIC The same `case_id % 20 == 0` sample is pulled from the Delta table and compared column by column
# MAGIC (same columns, same rows, numbers equal within 1e-6). Column order is not part of the check:
# MAGIC scoring selects features by name, so Spark's order is aligned to the reference first and the
# MAGIC number of moved columns is printed.

# COMMAND ----------

dbutils.widgets.text("catalog", "hc_credit")
dbutils.widgets.text(
    "reference_path", "/Volumes/hc_credit/raw/landing/reference/gold_reference_sample.parquet"
)
dbutils.widgets.text("modulus", "20")

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.getcwd())
import hc_lakehouse as hl
import pandas as pd
from pyspark.sql import functions as F

CATALOG = hl.identifier(dbutils.widgets.get("catalog"))
spark.conf.set("spark.sql.session.timeZone", "UTC")
MODULUS = int(dbutils.widgets.get("modulus"))

expected = pd.read_parquet(dbutils.widgets.get("reference_path"))
actual = hl.to_training_frame(
    spark.table(f"{CATALOG}.gold.application_features").filter(F.col("case_id") % MODULUS == 0)
)
print(f"reference: {expected.shape}, spark: {actual.shape}")

# Column order is cosmetic: scoring selects features by name (model.clean reindexes).
# Align Spark's order to the reference; missing or extra columns still fail below.
if set(actual.columns) == set(expected.columns) and list(actual.columns) != list(expected.columns):
    moved = [c for a, c in zip(actual.columns, expected.columns) if a != c]
    print(f"note: column order differs at {len(moved)} positions; aligned to the reference")
    actual = actual[list(expected.columns)]

problems = hl.compare_frames(actual, expected)
if problems:
    for p in problems:
        print("✗", p)
    raise AssertionError(f"{len(problems)} parity problems")
print("✓ Spark Gold matches the local pandas Gold on this sample")