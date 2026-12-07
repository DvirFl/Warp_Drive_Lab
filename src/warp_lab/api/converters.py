"""Domain-object -> API-schema converters, kept out of the route
functions so routes stay thin."""

from __future__ import annotations

from warp_lab.api.schemas import ScoreOut, ValidationCheckOut, ValidationOut
from warp_lab.physics.score_fields import SCORE_FIELD_NAMES
from warp_lab.physics.scoring import CandidateScore
from warp_lab.physics.validators import ValidationResult


def validation_to_schema(v: ValidationResult) -> ValidationOut:
    return ValidationOut(
        passed=v.passed,
        checks=[ValidationCheckOut(name=c.name, passed=c.passed, detail=c.detail) for c in v.checks],
    )


def score_to_schema(score: CandidateScore) -> ScoreOut:
    return ScoreOut(
        is_valid=score.is_valid,
        validation=validation_to_schema(score.validation),
        grid_points_evaluated=score.grid_points_evaluated,
        **{f: getattr(score, f) for f in SCORE_FIELD_NAMES},
    )

