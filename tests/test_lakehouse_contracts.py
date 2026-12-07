import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "databricks"))
from hc_contracts import (  # noqa: E402
    compare_frames,
    config_fingerprint,
    identifier,
    require_run_id,
    source_plan,
    validate_config,
)


def test_optional_source_is_not_reintroduced_from_an_older_run():
    cfg = {"tables": {"base": {}, "bureau": {"optional": True}}}
    previous = {"base": {"delta_version": 2}, "bureau": {"delta_version": 4}}
    current = {"base": {"delta_version": 5}}
    assert set(source_plan(cfg, previous, True)) == {"base", "bureau"}
    assert source_plan(cfg, current, True) == current


def test_replay_keeps_explicit_snapshot_and_silver_version():
    cfg = {"tables": {"base": {}}}
    assert source_plan(cfg, {"base": "snapshot-A"})["base"] == "snapshot-A"
    assert source_plan(cfg, {"base": {"delta_version": 0}}, True)["base"]["delta_version"] == 0
    with pytest.raises(ValueError, match="run_id"):
        require_run_id("")
    with pytest.raises(ValueError, match="Missing required"):
        source_plan(cfg, {})
    with pytest.raises(ValueError, match="Delta version"):
        source_plan(cfg, {"base": {}}, True)


def test_configuration_changes_cannot_reuse_run_identity():
    old = {"tables": {"static": {"columns": ["amountA"]}}}
    new = {"tables": {"static": {"columns": ["incomeA"]}}}
    validate_config(old, config_fingerprint(old))
    with pytest.raises(ValueError, match="Configuration differs"):
        validate_config(new, config_fingerprint(old))


def test_parity_detects_intraday_timestamp_change():
    expected = pd.DataFrame({"case_id": [1], "date_decision": pd.to_datetime(["2026-01-02 01:00"])})
    actual = expected.copy()
    actual["date_decision"] = pd.to_datetime(["2026-01-02 22:00"])
    assert compare_frames(actual, expected) == ["values differ in date_decision"]


def test_parity_checks_identifiers_exactly_and_allows_float_roundoff():
    expected = pd.DataFrame({"case_id": [1000000001], "value": [1.0]})
    actual = pd.DataFrame({"case_id": [1000000002], "value": [1.00000001]})
    assert compare_frames(actual, expected) == ["values differ in case_id"]


def test_catalog_identifier_validation():
    assert identifier("home_credit") == "home_credit"
    with pytest.raises(ValueError, match="identifier"):
        identifier("a; DROP TABLE b")
