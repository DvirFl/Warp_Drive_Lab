"""Machine-readable output for the CLI (D3).

Kept out of ``cli.py`` so the serialization rules are unit-testable without
Typer, and so the JSON shapes are defined in one place. Candidate records
reuse the API's ``CandidateOut`` schema and freshly computed scores reuse
``ScoreOut`` (via ``api.converters``), so ``warp-lab show 3 --format json``
and ``GET /candidates/3`` agree on field names.

Rules:
  * strict JSON only: NaN/+-inf become ``null`` (``json.dumps`` would
    otherwise emit bare ``NaN``, which most parsers reject);
  * JSON goes to stdout via plain ``typer.echo`` (no Rich markup/wrapping),
    errors go to stderr, so ``warp-lab report --format json | jq`` is safe.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from enum import Enum, StrEnum
from typing import Any

import numpy as np

from warp_lab.api.converters import score_to_schema
from warp_lab.api.schemas import CandidateOut
from warp_lab.physics.scoring import CandidateScore


class OutputFormat(StrEnum):
    table = "table"
    json = "json"


def to_jsonable(obj: Any) -> Any:
    """Recursively convert to strict-JSON-safe primitives."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, Enum):
        return to_jsonable(obj.value)
    if isinstance(obj, dt.datetime | dt.date):
        return obj.isoformat()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def dumps(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), indent=2, allow_nan=False)


def candidate_record(candidate: Any) -> dict[str, Any]:
    """DB ``Candidate`` row -> dict (same shape as the API's ``CandidateOut``)."""
    return CandidateOut.model_validate(candidate, from_attributes=True).model_dump(mode="json")


def stored_score_record(score: Any) -> dict[str, Any]:
    """DB ``Score`` row -> dict (everything except surrogate keys)."""
    return dict(score.model_dump(mode="json", exclude={"id", "candidate_id"}))


def fresh_score_record(score: CandidateScore) -> dict[str, Any]:
    """In-memory ``CandidateScore`` -> dict (same shape as the API's ``ScoreOut``)."""
    return score_to_schema(score).model_dump(mode="json")
