"""Canonical list of ``CandidateScore``'s numeric fields.

This used to be re-typed independently in five places (``db.models.Score``,
``api.schemas.ScoreOut``, ``cli.py``'s report columns,
``training.dataset.TARGET_FIELDS``, and ``api.routes.candidates.SCORE_FIELDS``)
with nothing catching it if they drifted apart.

Full codegen of the three class definitions (dataclass / SQLModel table /
Pydantic schema) was deliberately *not* done here — each framework wants
its own explicit field declarations for migrations/validation/IDE support,
and dynamically generating them would trade a small amount of duplication
for a much larger loss of readability. Instead: this tuple is the single
source of truth for *which fields exist and in what order*, the plumbing
functions that copy values between layers (``db.repositories``,
``api.converters``) now loop over it instead of hand-listing every field,
and ``tests/test_score_fields.py`` asserts all three class definitions
still agree with it — so drift is a test failure, not a silent bug.
"""

from __future__ import annotations

SCORE_FIELD_NAMES: tuple[str, ...] = (
    "effective_ftl_ratio",
    "habitable_volume_score",
    "total_abs_energy",
    "negative_energy_integral",
    "nec_violation_integral",
    "wec_violation_integral",
    "dec_violation_integral",
    "curvature_max",
    "tidal_force_inside",
    "horizon_penalty",
    "asymptotic_flatness_error",
    "smoothness_penalty",
    "novelty_score",
    "alcubierre_similarity",
    "simplicity_score",
)

# Fields that exist on CandidateScore/Score/ScoreOut but aren't part of the
# "pick a few numbers to predict/compare" set above (bookkeeping, not a score).
SCORE_META_FIELDS: tuple[str, ...] = ("is_valid", "grid_points_evaluated")
