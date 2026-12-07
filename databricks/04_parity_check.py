# Databricks notebook source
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
# MAGIC Upload it to `/Volumes/home_credit/raw/landing/reference/`, then run this notebook.
# MAGIC The same `case_id % 20 == 0` sample is pulled from the Delta table and compared column by column
# MAGIC (same columns, same order, same rows, numbers equal within 1e-6).

# COMMAND ----------

dbutils.widgets.text("catalog", "home_credit")
dbutils.widgets.text(
    "reference_path", "/Volumes/home_credit/raw/landing/reference/gold_reference_sample.parquet"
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

problems = hl.compare_frames(actual, expected)
if problems:
    for p in problems:
        print("✗", p)
    raise AssertionError(f"{len(problems)} parity problems")
print("✓ Spark Gold matches the local pandas Gold on this sample")
