"""The PySpark medallion port must build the same Gold table as the pandas pipeline."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")

from pyspark.sql import SparkSession  # noqa: E402

from home_credit.data import build_features, ingest, load_config  # noqa: E402
from home_credit.synthetic import generate  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "databricks"))
import hc_lakehouse as hl  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[2]")
        .appName("hc-parity")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def _realistic_source(root):
    """Synthetic sources reshaped like the Kaggle files: string dates, text categories."""
    config = generate(root, per_week=15)
    rng = np.random.default_rng(7)
    base = pd.read_parquet(root / "base.parquet")
    base["date_decision"] = base.date_decision.dt.strftime("%Y-%m-%d")
    base.to_parquet(root / "base.parquet", index=False)
    history = pd.read_parquet(root / "history.parquet")
    offsets = rng.integers(30, 900, len(history))
    history["lastpaymentD"] = (
        pd.Timestamp("2019-06-01") + pd.to_timedelta(offsets, unit="D")
    ).strftime("%Y-%m-%d")
    history.loc[history.sample(frac=0.2, random_state=1).index, "lastpaymentD"] = None
    history["statusL"] = rng.choice(["A", "K", "T", None], len(history))
    history.to_parquet(root / "history.parquet", index=False)
    payments = pd.read_parquet(root / "payments.parquet")
    payments["channelM"] = rng.choice(["web", "branch"], len(payments))
    payments.loc[payments.sample(frac=0.1, random_state=2).index, "paymentA"] = np.nan
    payments.to_parquet(root / "payments.parquet", index=False)
    return config


def _spark_gold(spark, config_path):
    cfg = load_config(config_path)
    root = (Path(config_path).parent / cfg["data_root"]).resolve()
    tables = {
        name: hl.standardize(
            hl.read_source(spark, paths, cfg["tables"][name]), name, cfg["tables"][name]
        )
        for name, paths in hl.resolve_sources(cfg, root).items()
    }
    hl.check_base(tables["base"])
    for name, frame in tables.items():
        hl.check_orphans(name, frame, tables["base"])
    gold = hl.build_gold(cfg, tables)
    assert hl.check_gold(gold, tables["base"]) == tables["base"].count()
    return hl.to_training_frame(gold)


def test_spark_gold_matches_pandas_gold(spark, tmp_path):
    config = _realistic_source(tmp_path / "source")
    cfg, tables, _ = ingest(config, tmp_path / "local")
    expected = build_features(cfg, tables)
    actual = _spark_gold(spark, config)
    assert "history__lastpaymentD__max__days_before_decision" in expected.columns
    assert hl.compare_frames(actual, expected) == []


def test_depth_two_parent_weighting(spark):
    data = spark.createDataFrame(
        [(1, 0, 0, 100.0), (1, 1, 0, 0.0), (1, 1, 1, 0.0), (1, 1, 2, 0.0)],
        "case_id long, num_group1 long, num_group2 long, amountA double",
    )
    row = hl.aggregate(data, {"depth": 2}).first()
    assert row["amountA__mean"] == 50 and row["parents"] == 2 and row["records"] == 2


def test_contract_violations_stop_the_pipeline(spark, tmp_path):
    config = generate(tmp_path / "source", per_week=2)
    cfg = load_config(config)
    spec = cfg["tables"]["history"]
    path = tmp_path / "source/history.parquet"
    frame = pd.read_parquet(path)
    pd.concat([frame, frame.iloc[:1]]).to_parquet(path, index=False)
    with pytest.raises(hl.DataQualityError, match="duplicate"):
        hl.standardize(hl.read_source(spark, [str(path)], spec), "history", spec)
    frame.loc[0, "case_id"] = 999999
    frame.to_parquet(path, index=False)
    history = hl.standardize(hl.read_source(spark, [str(path)], spec), "history", spec)
    base = spark.createDataFrame(pd.DataFrame({"case_id": range(64)}))
    with pytest.raises(hl.DataQualityError, match="orphan"):
        hl.check_orphans("history", history, base)


def test_schema_change_is_rejected():
    old = {"static": {"schema": {"case_id": "bigint"}, "rows": 100}}
    with pytest.raises(hl.DataQualityError, match="schema changed"):
        hl.drift_warnings(old, {"static": {"schema": {"case_id": "string"}, "rows": 100}})
    assert hl.drift_warnings(old, {"static": {"schema": {"case_id": "bigint"}, "rows": 300}})


def test_subday_date_intervals_match_pandas_in_both_directions(spark, tmp_path):
    base = pd.DataFrame(
        {
            "case_id": [1, 2],
            "date_decision": pd.to_datetime(["2026-01-02 01:00", "2026-01-01 23:00"]),
        }
    )
    history = pd.DataFrame(
        {
            "case_id": [1, 2],
            "num_group1": [0, 0],
            "paymentD": pd.to_datetime(["2026-01-01 23:00", "2026-01-02 01:00"]),
        }
    )
    cfg = {"tables": {"base": {"depth": 0}, "history": {"depth": 1}}}
    expected = build_features(cfg, {"base": base, "history": history})
    # Follow the real Parquet path; createDataFrame on naive Python datetimes
    # interprets values in the host timezone before Spark sees them.
    base.to_parquet(tmp_path / "base.parquet", index=False, coerce_timestamps="us")
    history.to_parquet(tmp_path / "history.parquet", index=False, coerce_timestamps="us")
    actual = hl.to_training_frame(
        hl.build_gold(
            cfg,
            {
                "base": spark.read.parquet(str(tmp_path / "base.parquet")),
                "history": spark.read.parquet(str(tmp_path / "history.parquet")),
            },
        )
    )
    assert hl.compare_frames(actual, expected) == []
    assert actual.history__paymentD__min__days_before_decision.tolist() == [0, -1]


def test_silver_projection_and_nan_semantics(spark):
    data = spark.createDataFrame(
        [(1, 0, float("nan"), 99.0), (1, 1, 2.0, 88.0)],
        "case_id long, num_group1 long, amountA double, unusedA double",
    )
    spec = {"keys": ["case_id", "num_group1"], "columns": ["amountA"], "depth": 1}
    result = hl.standardize(data, "history", spec)
    assert "unusedA" not in result.columns
    assert hl.aggregate(result, spec).first()["amountA__mean"] == 2.0
    with pytest.raises(hl.DataQualityError, match="missing configured columns"):
        hl.standardize(data.drop("amountA"), "history", spec)


def test_string_timestamp_preserves_time_of_day(spark):
    frame = spark.createDataFrame(
        [(1, "2026-01-02 13:45:00")], "case_id long, date_decision string"
    )
    result = hl.to_training_frame(hl.standardize(frame, "base", {"keys": ["case_id"]})).iloc[0]
    assert result.date_decision.hour == 13 and result.date_decision.minute == 45


def test_notebook_helper_references_exist():
    import ast

    root = Path(__file__).resolve().parents[1] / "databricks"
    for notebook in root.glob("0*.py"):
        for node in ast.walk(ast.parse(notebook.read_text())):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "hl"
            ):
                assert hasattr(hl, node.attr), f"{notebook.name}: missing hl.{node.attr}"
