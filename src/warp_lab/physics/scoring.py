"""Multi-objective scoring (spec section 11).

``score_candidate`` is the single entry point search/storage code calls:
validate first (cheap, can reject early), then — only if valid — run one
grid pass through the full physics stack and reduce it to the fixed set
of scalar/vector fields below. Every field is a numeric summary of an
approximate, finite-grid evaluation: see each physics submodule's
docstring for what's exact vs. sampled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from warp_lab.config import settings
from warp_lab.metrics.base import EvaluationGrid, MetricCandidate
from warp_lab.metrics.descriptors import Descriptors, alcubierre_similarity, compute_descriptors
from warp_lab.metrics.sampling import GridLike, resolve_grid
from warp_lab.physics.evaluation import PointBundle, evaluate_candidate_over_grid
from warp_lab.physics.ftl import FTLReport, evaluate_ftl
from warp_lab.physics.ftl_options import current_ftl_options, validate_ftl_measure
from warp_lab.physics.navigation import NavigationConfig
from warp_lab.physics.observer import current_observer, use_observer, validate_observer
from warp_lab.physics.tidal import evaluate_tidal
from warp_lab.physics.validators import ValidationResult, validate_candidate
from warp_lab.tensors.backend import TensorBackend, use_backend


def _param_complexity(obj: object) -> int:
    """Crude Occam's-razor complexity count: number of leaf scalars in the
    (possibly nested) params structure."""
    if isinstance(obj, dict):
        return sum(_param_complexity(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_param_complexity(v) for v in obj)
    return 1


@dataclass
class CandidateScore:
    is_valid: bool
    validation: ValidationResult

    effective_ftl_ratio: float = 0.0
    habitable_volume_score: float = 0.0
    total_abs_energy: float = 0.0
    negative_energy_integral: float = 0.0
    # Same integral with the Eulerian (slice-normal) observer's density: the textbook quantity, and the one to
    # convert to physical units. Not part of the fitness, not persisted (docs/HANDOFF.md section 4).
    eulerian_negative_energy_integral: float = 0.0
    nec_violation_integral: float = 0.0
    wec_violation_integral: float = 0.0
    dec_violation_integral: float = 0.0
    curvature_max: float = 0.0
    tidal_force_inside: float = 0.0
    horizon_penalty: float = 0.0
    asymptotic_flatness_error: float = 0.0
    smoothness_penalty: float = 0.0
    novelty_score: float = 0.0  # filled in by search/novelty.py against a population
    alcubierre_similarity: float = 0.0
    simplicity_score: float = 0.0

    ftl_report: FTLReport | None = None
    descriptors: Descriptors | None = None
    grid_points_evaluated: int = 0
    # which density built total_abs_energy / negative_energy_integral (physics/observer.py); not persisted
    observer: str = "static"

    def as_dict(self) -> dict:
        d = {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("validation", "ftl_report", "descriptors")
        }
        if d.get("observer") == "static":  # keep the historical dict (and its hashes) for the default
            d.pop("observer")
        d["validation_passed"] = self.validation.passed
        d["validation_reasons"] = self.validation.reasons
        return d


def score_candidate(
    candidate: MetricCandidate,
    grid: GridLike | None = None,
    ftl_endpoints: tuple[np.ndarray, np.ndarray] | None = None,
    skip_ftl: bool = False,
    backend: TensorBackend | str | None = None,
    ftl_measure: str | None = None,
    ftl_navigation: NavigationConfig | None = None,
    observer: str | None = None,
) -> CandidateScore:
    """Score ``candidate``. ``backend`` picks the tensor engine for this call only
    (``numeric`` / ``autodiff`` / ``auto``); ``None`` keeps the ambient choice
    (``settings.tensor_backend`` or an enclosing ``use_backend``). See tensors/backend.py.

    ``ftl_measure`` picks what ``effective_ftl_ratio`` is: ``"declared"`` (default, the historical value:
    declared velocity, 0 if the assumed path is not timelike) or ``"navigation"`` (the geometry-derived
    earliest-arrival ratio of ``physics.navigation``, configured by ``ftl_navigation``; opt-in because it
    changes the fitness and costs a lattice solve); ``None`` keeps the ambient choice (``use_ftl_measure`` or
    ``settings.ftl_measure``, default ``"declared"``; see ``physics/ftl_options.py``).

    ``observer`` picks the energy density behind ``total_abs_energy`` and ``negative_energy_integral`` (the
    fitness's energy term): ``"static"`` (legacy, default) or ``"eulerian"`` (slice-normal observer; see
    ``physics/observer.py``); ``None`` keeps the ambient choice (``use_observer`` or
    ``settings.energy_observer``)."""
    ambient = current_ftl_options()  # ``None`` arguments keep the ambient choice (default: declared)
    measure = validate_ftl_measure(ftl_measure if ftl_measure is not None else ambient.measure)
    nav_config = ftl_navigation if ftl_navigation is not None else ambient.navigation
    with use_backend(backend), use_observer(observer):
        return _score_candidate(candidate, grid, ftl_endpoints, skip_ftl, measure, nav_config)


def _score_candidate(
    candidate: MetricCandidate,
    grid: GridLike | None,
    ftl_endpoints: tuple[np.ndarray, np.ndarray] | None,
    skip_ftl: bool,
    ftl_measure: str = "declared",
    ftl_navigation: NavigationConfig | None = None,
) -> CandidateScore:
    validation = validate_candidate(candidate)
    if not validation.passed:
        return CandidateScore(is_valid=False, validation=validation)

    grid = grid or EvaluationGrid(
        t=0.0, half_extent=settings.grid_half_extent, n_per_axis=settings.grid_points_per_axis
    )
    grid = resolve_grid(grid, candidate)  # ImportanceGridSpec -> per-candidate sampled grid
    points: list[PointBundle] = evaluate_candidate_over_grid(candidate, grid)
    w = grid.weights  # per-point volume elements (all == dx^3 for a uniform grid)

    observer = validate_observer(current_observer())
    if observer == "eulerian":  # undefined (nan) points contribute 0, as in eulerian_negative_energy_integral
        rho = np.nan_to_num(np.array([p.energy.energy_density_eulerian for p in points]), nan=0.0)
    else:
        rho = np.array([p.energy.energy_density_static for p in points])
    nec_min = np.array([p.energy.nec_min for p in points])
    wec_min = np.array([p.energy.wec_min for p in points])
    dec_frac = np.array([p.energy.dec_violation_fraction for p in points])
    kretschmann = np.array([p.tensors.kretschmann for p in points])
    tidal_mag = np.array([p.tidal.max_abs_eigenvalue for p in points])
    horizon_like = np.array([p.horizon.horizon_like for p in points])
    horizon_penalties = np.array([p.horizon.penalty for p in points])

    total_abs_energy = float(np.sum(np.abs(rho) * w))
    negative_energy_integral = float(np.sum(np.maximum(0.0, -rho) * w))
    rho_eulerian = np.array([p.energy.energy_density_eulerian for p in points])
    eulerian_negative_energy_integral = float(np.nansum(np.maximum(0.0, -rho_eulerian) * w))
    nec_violation_integral = float(np.sum(np.maximum(0.0, -nec_min) * w))
    wec_violation_integral = float(np.sum(np.maximum(0.0, -wec_min) * w))
    dec_violation_integral = float(np.sum(dec_frac * w))
    curvature_max = float(np.max(np.abs(kretschmann)))
    horizon_penalty = float(np.max(horizon_penalties))

    habitable_mask = (
        (tidal_mag < settings.tidal_comfort_threshold)
        & (np.abs(kretschmann) < settings.curvature_comfort_threshold)
        & (~horizon_like)
    )
    habitable_volume_score = float(np.sum(w * habitable_mask) / np.sum(w))  # volume fraction

    tidal_inside = evaluate_tidal(candidate, np.array([grid.t, 0.0, 0.0, 0.0]))

    from warp_lab.physics.validators import check_asymptotic_flatness, check_smoothness

    flat_check = check_asymptotic_flatness(candidate, grid.t)
    smooth_check = check_smoothness(candidate, np.array([grid.t, 0.0, 0.0, 0.0]))

    ftl_report: FTLReport | None = None
    effective_ftl_ratio = 0.0
    if not skip_ftl:
        if ftl_endpoints is not None:
            a, b = ftl_endpoints
        else:
            d = settings.grid_half_extent * 2.0
            direction = candidate.characteristic_direction()
            a, b = np.array([0.0, 0.0, 0.0]), direction * d
        ftl_report = evaluate_ftl(candidate, a, b, measure=ftl_measure, navigation=ftl_navigation)
        if ftl_measure == "navigation":  # the signal path is causal by construction; no straight-path gate
            effective_ftl_ratio = ftl_report.ftl_ratio
        else:
            effective_ftl_ratio = ftl_report.ftl_ratio if ftl_report.is_timelike_throughout else 0.0

    # Descriptors are unweighted point statistics (fractions, means) calibrated against
    # ``alcubierre_reference_descriptors`` on a uniform grid, so feeding them importance-
    # sampled points would bias them toward the features. For sampled grids let them
    # evaluate their own default uniform grid instead.
    descriptors = compute_descriptors(
        candidate,
        points=points if grid.is_uniform else None,
        geodesic_shortcut_score=effective_ftl_ratio,
    )
    similarity = alcubierre_similarity(descriptors)
    simplicity = 1.0 / (1.0 + _param_complexity(candidate.params))

    return CandidateScore(
        is_valid=True,
        validation=validation,
        effective_ftl_ratio=effective_ftl_ratio,
        habitable_volume_score=habitable_volume_score,
        total_abs_energy=total_abs_energy,
        negative_energy_integral=negative_energy_integral,
        eulerian_negative_energy_integral=eulerian_negative_energy_integral,
        nec_violation_integral=nec_violation_integral,
        wec_violation_integral=wec_violation_integral,
        dec_violation_integral=dec_violation_integral,
        curvature_max=curvature_max,
        tidal_force_inside=tidal_inside.max_abs_eigenvalue,
        horizon_penalty=horizon_penalty,
        asymptotic_flatness_error=flat_check.value or 0.0,
        smoothness_penalty=smooth_check.value or 0.0,
        novelty_score=0.0,
        alcubierre_similarity=similarity,
        simplicity_score=simplicity,
        ftl_report=ftl_report,
        descriptors=descriptors,
        grid_points_evaluated=len(points),
        observer=observer,
    )
