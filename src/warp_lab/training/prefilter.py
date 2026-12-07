"""The point of training/ in one function: generate a big batch cheaply,
use the surrogate to *guess* which ones are worth the expensive physics
pipeline, and only run that pipeline on the promising subset.

This demo also runs the full pipeline on the *entire* batch, purely to
report how good the surrogate's guess was (recall@k against the true
ranking) — a real deployment would skip that and just trust the
surrogate, which is where the wall-clock savings actually come from.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import GridLike
from warp_lab.physics.scoring import score_candidate
from warp_lab.training.features import featurize_params
from warp_lab.training.surrogate import SurrogateModel


@dataclass
class PrefilterDemoResult:
    n_generated: int
    top_k: int
    target_field: str
    featurize_and_predict_seconds: float
    full_eval_all_seconds: float
    selective_eval_seconds: float
    recall_at_k: float
    predicted_top_ids: list[int]
    true_top_ids: list[int]


def run_prefilter_demo(
    surrogate: SurrogateModel,
    n_generated: int,
    top_k: int,
    target_field: str = "effective_ftl_ratio",
    families: tuple[str, ...] | None = None,
    seed: int | None = None,
    grid: GridLike | None = None,
) -> PrefilterDemoResult:
    from warp_lab.metrics.base import FAMILIES

    families = families or FAMILIES
    rng = np.random.default_rng(seed)

    candidates = [sample_candidate(families[i % len(families)], rng) for i in range(n_generated)]

    t0 = time.time()
    features = np.stack([featurize_params(c.family, c.params) for c in candidates])
    predicted = surrogate.predict(features)[target_field]
    predicted_order = np.argsort(predicted)[::-1]
    predicted_top_idx = set(predicted_order[:top_k].tolist())
    t_predict = time.time() - t0

    t0 = time.time()
    all_scores = [score_candidate(c, grid=grid) for c in candidates]
    t_full = time.time() - t0

    true_values = np.array(
        [getattr(s, target_field) if s.is_valid else -np.inf for s in all_scores]
    )
    true_order = np.argsort(true_values)[::-1]
    true_top_idx = set(true_order[:top_k].tolist())

    recall = len(predicted_top_idx & true_top_idx) / top_k

    t0 = time.time()
    for i in predicted_top_idx:
        score_candidate(candidates[i], grid=grid)
    t_selective = time.time() - t0

    return PrefilterDemoResult(
        n_generated=n_generated,
        top_k=top_k,
        target_field=target_field,
        featurize_and_predict_seconds=t_predict,
        full_eval_all_seconds=t_full,
        selective_eval_seconds=t_selective,
        recall_at_k=recall,
        predicted_top_ids=sorted(predicted_top_idx),
        true_top_ids=sorted(true_top_idx),
    )
