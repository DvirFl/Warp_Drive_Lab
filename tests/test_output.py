"""Unit tests for warp_lab.output (strict-JSON serialization rules, D3)."""

from __future__ import annotations

import datetime as dt
import json
import math
from types import SimpleNamespace

import numpy as np

from warp_lab.output import OutputFormat, candidate_record, dumps, to_jsonable


def test_non_finite_floats_become_null_and_output_is_strict_json():
    payload = {"a": float("nan"), "b": [math.inf, -math.inf, 1.5], "c": {"d": np.float64("nan")}}
    assert to_jsonable(payload) == {"a": None, "b": [None, None, 1.5], "c": {"d": None}}
    # allow_nan=False would raise if anything non-finite slipped through
    assert json.loads(dumps(payload))["a"] is None


def test_numpy_datetime_and_enum_are_converted():
    out = to_jsonable({
        "arr": np.array([[1.0, np.nan]]),
        "i": np.int64(3),
        "when": dt.datetime(2026, 1, 2, 3, 4, 5),
        "fmt": OutputFormat.json,
        "t": (1, 2),
    })  # fmt: skip
    assert out == {"arr": [[1.0, None]], "i": 3, "when": "2026-01-02T03:04:05", "fmt": "json", "t": [1, 2]}


def test_candidate_record_matches_api_shape():
    row = SimpleNamespace(
        id=7, family="minkowski", label="x", params={"k": 1}, metric_self_consistent=True,
        run_id=None, created_at=dt.datetime(2026, 1, 1),
    )  # fmt: skip
    rec = candidate_record(row)
    assert rec["id"] == 7 and rec["params"] == {"k": 1} and rec["run_id"] is None
    assert rec["created_at"].startswith("2026-01-01")
