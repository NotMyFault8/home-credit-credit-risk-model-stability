"""PySpark port of src/home_credit/data.py for the Databricks medallion pipeline.

Pure transformation and validation logic lives here so it can be unit-tested with a
local SparkSession (tests/test_spark_parity.py). Delta reads and writes stay in the
notebooks. Every rule mirrors the pandas implementation so both produce the same Gold
table: same grain checks, same aggregation semantics, same column names and order.

Serverless-compatible: no RDD / SparkContext APIs and no cache() or persist().
"""

import hashlib
import json
from functools import reduce
from pathlib import Path

from hc_contracts import compare_frames as compare_frames
from hc_contracts import config_fingerprint as config_fingerprint
from hc_contracts import identifier as identifier
from hc_contracts import require_run_id as require_run_id
from hc_contracts import source_plan as source_plan
from hc_contracts import validate_config as validate_config
from pyspark.sql import functions as F
from pyspark.sql import types as T

FEATURE_VERSION = "aggregate-v1"
RESERVED = {"case_id", "target", "WEEK_NUM", "MONTH", "date_decision", "num_group1", "num_group2"}
METADATA = ["_snapshot_id", "_source_file", "_ingested_at"]
DATE_TYPES = (T.DateType, T.TimestampType, T.TimestampNTZType)


class DataQualityError(ValueError):
    """Raised when a source violates the data contract. Stops the pipeline."""


# ---------------------------------------------------------------- Bronze helpers


def load_config(path):
    """Read configs/kaggle.yaml, the same source manifest the local pipeline uses."""
    import yaml

    with open(path) as stream:
        return yaml.safe_load(stream)


def file_sha256(path):
    """Content hash of one source file (same algorithm as home_credit.common.digest)."""
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_id(hashes):
    """Content-addressed snapshot ID; identical to the local pipeline's Bronze folder name."""
    return hashlib.sha256("".join(hashes).encode()).hexdigest()[:16]


def resolve_sources(cfg, data_root):
    """Return {name: sorted file paths} for every configured source that exists."""
    found = {}
    for name, spec in cfg["tables"].items():
        paths = sorted(str(p) for p in Path(data_root).glob(spec["glob"]))
        if not paths:
            if spec.get("optional", False):
                continue
            raise DataQualityError(f"Missing required source: {name}")
        found[name] = paths
    if "base" not in found:
        raise DataQualityError("A base table is required")
    return found


def _common_type(types):
    """Supertype for a column whose type differs between files of one source."""
    concrete = [t for t in types if not isinstance(t, T.NullType)]
    if not concrete:
        return T.StringType()
    if all(t == concrete[0] for t in concrete):
        return concrete[0]
    if all(isinstance(t, T.NumericType) for t in concrete):
        return T.DoubleType()
    return T.StringType()


def read_source(spark, paths, spec):
    """Read one source's files, project configured columns, align types, tag each row's file.

    Files sharing a glob are stacked vertically (the local pipeline uses polars
    diagonal_relaxed concat for the same thing).
    """
    wanted = list(dict.fromkeys(spec["keys"] + spec.get("columns", [])))
    frames = []
    for path in paths:
        frame = spark.read.parquet(path)
        if spec.get("columns"):
            missing = [c for c in wanted if c not in frame.columns]
            if missing:
                raise DataQualityError(f"{Path(path).name}: missing configured columns {missing}")
            frame = frame.select(*wanted)
        frames.append(frame.withColumn("_source_file", F.lit(Path(path).name)))
    types = {}
    for frame in frames:
        for field in frame.schema.fields:
            types.setdefault(field.name, []).append(field.dataType)
    target = {name: _common_type(seen) for name, seen in types.items()}
    aligned = [
        frame.select(
            *[
                F.col(f"`{f.name}`").cast(target[f.name]).alias(f.name)
                if f.dataType != target[f.name]
                else F.col(f"`{f.name}`")
                for f in frame.schema.fields
            ]
        )
        for frame in frames
    ]
    return reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), aligned)


# ---------------------------------------------------------------- Silver checks


def _exists(frame):
    return frame.limit(1).count() > 0


def standardize(frame, name, spec, case_modulus=1):
    """Silver rules for one source: grain keys, leakage guard, typed dates.

    Raises DataQualityError with the same messages as the local pipeline.
    """
    frame = frame.drop(*[c for c in METADATA if c in frame.columns])
    if case_modulus > 1:
        frame = frame.filter(F.col("case_id") % case_modulus == 0)
    if spec.get("columns"):
        wanted = list(dict.fromkeys(spec["keys"] + spec["columns"]))
        missing = set(wanted) - set(frame.columns)
        if missing:
            raise DataQualityError(f"{name}: missing configured columns {sorted(missing)}")
        frame = frame.select(*wanted)
    keys = spec["keys"]
    if not set(keys) <= set(frame.columns):
        raise DataQualityError(f"{name}: missing grain keys {keys}")
    any_null = reduce(lambda a, b: a | b, [F.col(k).isNull() for k in keys])
    duplicated = frame.groupBy(*keys).count().filter(F.col("count") > 1)
    if _exists(frame.filter(any_null)) or _exists(duplicated):
        raise DataQualityError(f"{name}: null or duplicate grain keys {keys}")
    if name != "base" and ("target" in frame.columns or "WEEK_NUM" in frame.columns):
        raise DataQualityError(f"{name}: reserved outcome/time fields in history")
    types = dict(frame.dtypes)
    for col in frame.columns:
        if not (col.endswith("D") or col == "date_decision"):
            continue
        if types[col] in ("date", "timestamp", "timestamp_ntz"):
            continue
        parsed = F.expr(f"try_cast(`{col}` AS TIMESTAMP)")
        if _exists(frame.filter(F.col(col).isNotNull() & parsed.isNull())):
            raise DataQualityError(f"{name}: unparseable dates in {col}")
        frame = frame.withColumn(col, parsed)
    for field in frame.schema.fields:
        if isinstance(field.dataType, (T.FloatType, T.DoubleType)):
            frame = frame.withColumn(
                field.name, F.when(F.isnan(F.col(field.name)), None).otherwise(F.col(field.name))
            )
    return frame


def check_base(base):
    required = {"case_id", "date_decision", "WEEK_NUM"}
    if not required <= set(base.columns):
        raise DataQualityError("Base requires case_id, date_decision, WEEK_NUM")
    nulls = reduce(lambda a, b: a | b, [F.col(c).isNull() for c in sorted(required)])
    if _exists(base.filter(nulls)):
        raise DataQualityError("Null base identifiers or time fields")
    if "target" in base.columns:
        bad = F.col("target").isNull() | ~F.col("target").isin(0, 1)
        if _exists(base.filter(bad)):
            raise DataQualityError("Training target must be binary and non-null")


def check_orphans(name, frame, base):
    orphans = (
        frame.select("case_id").distinct().join(base.select("case_id"), "case_id", "left_anti")
    )
    if _exists(orphans):
        raise DataQualityError(f"{name}: orphan case_id")


def schema_dict(frame):
    return {c: t for c, t in frame.dtypes if c not in METADATA}


def drift_warnings(previous, current):
    """Compare this run's source summaries with the last manifest.

    Schema change -> error (needs a reviewed new version); >50% row change -> warning.
    """
    warnings = []
    for name, now in current.items():
        old = previous.get(name)
        if old and old["schema"] != now["schema"]:
            raise DataQualityError(f"{name}: schema changed; use a new output version after review")
        if old and old["rows"] and not 0.5 <= now["rows"] / old["rows"] <= 1.5:
            warnings.append(f"{name}: row volume changed by more than 50%")
    for name in set(previous) - set(current):
        warnings.append(f"{name}: optional source is now unavailable")
    return warnings


def data_version(sources):
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- Gold features


def _is_date(dtype):
    return isinstance(dtype, DATE_TYPES)


def split_columns(frame):
    """Same buckets as pandas select_dtypes: numbers, dates, everything else (incl. bool)."""
    numeric, dates, categories = [], [], []
    for field in frame.schema.fields:
        if field.name in RESERVED:
            continue
        if _is_date(field.dataType):
            dates.append(field.name)
        elif isinstance(field.dataType, T.NumericType):
            numeric.append(field.name)
        else:
            categories.append(field.name)
    return numeric, dates, categories


def aggregate(frame, spec):
    """One row per case_id.

    Depth 1: mean/min/max for numbers, min/max for dates, distinct count for categories.
    Depth 2: summarize each (case_id, num_group1) parent first, then average the parent
    summaries so every parent has equal weight; `parents` counts distinct parents.
    """
    depth = spec["depth"]
    keys = ["case_id", "num_group1"] if depth == 2 else ["case_id"]
    numeric, dates, categories = split_columns(frame)
    exprs = []
    for c in numeric:
        exprs += [
            F.avg(c).alias(f"{c}__mean"),
            F.min(c).alias(f"{c}__min"),
            F.max(c).alias(f"{c}__max"),
        ]
    for c in dates:
        exprs += [F.min(c).alias(f"{c}__min"), F.max(c).alias(f"{c}__max")]
    for c in categories:
        exprs.append(F.countDistinct(c).alias(f"{c}__nunique"))
    exprs.append(F.count(F.lit(1)).alias("records"))
    result = frame.groupBy(*keys).agg(*exprs)
    if depth == 2:
        second = []
        for field in result.schema.fields:
            if field.name in keys:
                continue
            if _is_date(field.dataType):
                agg = F.min if field.name.endswith("__min") else F.max
            else:
                agg = F.avg
            second.append(agg(field.name).alias(field.name))
        second.append(F.countDistinct("num_group1").alias("parents"))
        result = result.groupBy("case_id").agg(*second)
    return result


def build_gold(cfg, tables):
    """Join every source onto the base table, one row per application.

    Column order matches home_credit.data.build_features so the existing training code
    sees the same feature layout.
    """
    base = tables["base"]
    gold, order = base, list(base.columns)
    for name, spec in cfg["tables"].items():
        if name == "base" or name not in tables:
            continue
        frame = tables[name]
        if spec["depth"]:
            frame = aggregate(frame, spec)
        renamed = [c for c in frame.columns if c != "case_id"]
        frame = frame.select(
            "case_id",
            *[F.col(f"`{c}`").alias(f"{name}__{c}") for c in renamed],
            F.lit(1).alias("__present"),
        )
        gold = gold.join(frame, "case_id", "left")
        gold = gold.withColumn(
            f"{name}__available", F.coalesce(F.col("__present"), F.lit(0)).cast("bigint")
        ).drop("__present")
        order += [f"{name}__{c}" for c in renamed] + [f"{name}__available"]
    types = dict(gold.dtypes)
    kept, derived = [], []
    for col in order:
        if col != "date_decision" and types[col] in ("date", "timestamp", "timestamp_ntz"):
            name = f"{col}__days_before_decision"
            gold = gold.withColumn(
                name,
                F.floor(
                    (
                        F.unix_micros(F.col("date_decision").cast("timestamp"))
                        - F.unix_micros(F.col(f"`{col}`").cast("timestamp"))
                    )
                    / F.lit(86400000000)
                ),
            )
            derived.append(name)
        else:
            kept.append(col)
    return gold.select(*[F.col(f"`{c}`") for c in kept + derived])


def check_gold(gold, base):
    """Gold grain: exactly one row per base application."""
    stats = gold.agg(
        F.count(F.lit(1)).alias("rows"), F.countDistinct("case_id").alias("ids")
    ).first()
    base_rows = base.count()
    if stats["rows"] != base_rows or stats["rows"] != stats["ids"]:
        raise DataQualityError(
            f"Gold grain violation: rows={stats['rows']} ids={stats['ids']} base={base_rows}"
        )
    return stats["rows"]


# ---------------------------------------------------------------- Hand-off and parity


def to_training_frame(gold):
    """Gold Delta -> pandas in the dtypes the existing home_credit.model code expects."""
    import pandas as pd

    frame = gold.toPandas()
    frame["date_decision"] = pd.to_datetime(frame["date_decision"])
    return frame.sort_values("case_id").reset_index(drop=True)
