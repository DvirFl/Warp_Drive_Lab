"""Build (X, Y) training arrays from whatever is already in the database
— no separate data-collection step, `run-random` runs *are* the training
data collection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlmodel import Session, select

from warp_lab.db.models import Candidate, Score, require_id
from warp_lab.metrics.base import FAMILIES
from warp_lab.physics.score_fields import SCORE_FIELD_NAMES
from warp_lab.training.features import FEATURE_NAMES, featurize_params

# Score fields worth predicting cheaply. A deliberate subset of
# SCORE_FIELD_NAMES, not all of it — excludes fields that are
# ~always zero/uninformative for most candidates (novelty_score depends
# on a specific archive state, not an intrinsic property of the
# candidate) or that saturate/degenerate too easily for a small
# RandomForest to learn anything from (the *_integral fields other than
# negative/nec are highly correlated with nec_violation_integral).
TARGET_FIELDS = (
    "effective_ftl_ratio",
    "habitable_volume_score",
    "negative_energy_integral",
    "nec_violation_integral",
    "curvature_max",
    "horizon_penalty",
    "alcubierre_similarity",
)
assert set(TARGET_FIELDS) <= set(SCORE_FIELD_NAMES), "TARGET_FIELDS references an unknown score field"


@dataclass
class Dataset:
    x: np.ndarray  # (n_samples, n_features)
    y: np.ndarray  # (n_samples, n_targets)
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    candidate_ids: list[int]
    n_skipped_non_generative: int = 0


def build_training_dataset(
    session: Session, valid_only: bool = True, target_fields: tuple[str, ...] = TARGET_FIELDS
) -> Dataset:
    """Featurize every stored (candidate, score) pair whose family is one
    of the 9 generative search-space families (``metrics.base.FAMILIES``).

    Literature reference candidates (``ingestion.known_metrics`` —
    Natario, Van Den Broeck) are deliberately excluded: ``features.py``'s
    block-sparse schema has no block for their parameterization (it
    would need one per literature metric, for a population that's always
    exactly 1 of each and never grows from generation), and there are
    never enough of them to be worth learning over anyway. Skipped count
    is reported on the returned ``Dataset`` rather than silently dropped.
    """
    stmt = select(Candidate, Score).join(Score, Score.candidate_id == Candidate.id)  # type: ignore[arg-type]
    if valid_only:
        stmt = stmt.where(Score.is_valid == True)  # noqa: E712
    all_rows = session.exec(stmt).all()
    rows = [(c, s) for c, s in all_rows if c.family in FAMILIES]
    n_skipped = len(all_rows) - len(rows)

    if not rows:
        return Dataset(
            x=np.zeros((0, len(FEATURE_NAMES))), y=np.zeros((0, len(target_fields))),
            feature_names=FEATURE_NAMES, target_names=target_fields, candidate_ids=[],
            n_skipped_non_generative=n_skipped,
        )  # fmt: skip

    xs, ys, ids = [], [], []
    for cand, score in rows:
        xs.append(featurize_params(cand.family, cand.params))
        ys.append([getattr(score, f) for f in target_fields])
        ids.append(require_id(cand))

    return Dataset(
        x=np.stack(xs), y=np.array(ys, dtype=float),
        feature_names=FEATURE_NAMES, target_names=target_fields, candidate_ids=ids,
        n_skipped_non_generative=n_skipped,
    )  # fmt: skip
