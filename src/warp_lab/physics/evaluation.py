"""Shared per-grid-point physics evaluation.

Both ``physics/scoring.py`` and ``metrics/descriptors.py`` need "run the
whole physics stack at this point" — this module does that exactly once
per point so the two don't each re-run finite-difference tensor
computations independently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from warp_lab.metrics.base import EvaluationGrid, MetricCandidate
from warp_lab.physics.energy_conditions import EnergyConditionReport, evaluate_energy_conditions
from warp_lab.physics.horizons import HorizonReport, evaluate_horizon_warning
from warp_lab.physics.tidal import TidalReport, evaluate_tidal
from warp_lab.tensors.backend import evaluate_point
from warp_lab.tensors.numeric import PointEvaluation


@dataclass
class PointBundle:
    coords: np.ndarray
    tensors: PointEvaluation
    energy: EnergyConditionReport
    tidal: TidalReport
    horizon: HorizonReport


def evaluate_candidate_at_point(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> PointBundle:
    coords = np.asarray(coords, dtype=float)
    tensors = evaluate_point(candidate, coords, h)
    energy = evaluate_energy_conditions(tensors.stress_energy, tensors.g)
    tidal = evaluate_tidal(candidate, coords, h)
    horizon = evaluate_horizon_warning(candidate, coords)
    return PointBundle(coords, tensors, energy, tidal, horizon)


def evaluate_candidate_over_grid(
    candidate: MetricCandidate, grid: EvaluationGrid, h: float | None = None
) -> list[PointBundle]:
    return [evaluate_candidate_at_point(candidate, coords, h) for coords in grid]
