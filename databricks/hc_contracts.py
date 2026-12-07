"""Pure run-lineage validation shared by the Databricks notebooks."""

import hashlib
import json
import re


def config_fingerprint(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def identifier(value):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Catalog must be a simple SQL identifier")
    return value


def require_run_id(value):
    if not value or not value.strip():
        raise ValueError("Set run_id to the successful Bronze run ID before continuing")
    return value.strip()


def validate_config(cfg, recorded_hash):
    if config_fingerprint(cfg) != recorded_hash:
        raise ValueError("Configuration differs from the selected Bronze run; start a new run")


def source_plan(cfg, sources, require_versions=False):
    """Use only sources explicitly present in this run, never all existing tables."""
    unknown = set(sources) - set(cfg["tables"])
    if unknown:
        raise ValueError(f"Unknown recorded sources: {sorted(unknown)}")
    result = {}
    for name, spec in cfg["tables"].items():
        if name not in sources:
            if spec.get("optional"):
                continue
            raise ValueError(f"Missing required source: {name}")
        item = sources[name]
        if require_versions:
            version = item.get("delta_version")
            if type(version) is not int or version < 0:
                raise ValueError(f"{name}: missing valid Silver Delta version")
        result[name] = item
    return result


def compare_frames(actual, expected, atol=1e-6, rtol=1e-9):
    """Row-aligned comparison of two pandas Gold frames. Returns a list of problems."""
    import numpy as np
    import pandas as pd

    problems = []
    if list(actual.columns) != list(expected.columns):
        missing = [c for c in expected.columns if c not in actual.columns]
        extra = [c for c in actual.columns if c not in expected.columns]
        problems.append(f"column mismatch: missing={missing} extra={extra}")
        if missing or extra:
            return problems
        problems.append("column order differs")
    if len(actual) != len(expected):
        return problems + [f"row count {len(actual)} != {len(expected)}"]
    actual = actual.sort_values("case_id").reset_index(drop=True)
    expected = expected.sort_values("case_id").reset_index(drop=True)
    for col in expected.columns:
        a, e = actual[col], expected[col]
        if pd.api.types.is_datetime64_any_dtype(e) or pd.api.types.is_datetime64_any_dtype(a):
            try:
                pd.testing.assert_series_equal(
                    pd.to_datetime(a), pd.to_datetime(e), check_dtype=False, check_names=False
                )
                same = True
            except AssertionError:
                same = False
        elif col == "case_id":
            same = a.tolist() == e.tolist()
        elif pd.api.types.is_numeric_dtype(e) and pd.api.types.is_numeric_dtype(a):
            av, ev = (
                a.to_numpy(dtype="float64", na_value=np.nan),
                e.to_numpy(dtype="float64", na_value=np.nan),
            )
            same = bool(np.allclose(av, ev, atol=atol, rtol=rtol, equal_nan=True))
        else:
            same = a.astype("string").fillna("<NA>").equals(e.astype("string").fillna("<NA>"))
        if not same:
            problems.append(f"values differ in {col}")
    return problems
