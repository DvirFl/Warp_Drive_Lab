"""Geometry-derived FTL measure (physics/navigation.py, navigation_jax.py): the pre-registered checks of
experiments/PREREG_finding19.md (L = local algebra, M = Minkowski, A = Alcubierre vs an independent ODE
oracle, C = documented limitation, W = wiring/defaults unchanged, G = JAX/GPU-capable solver).

Tolerances are the ones written down BEFORE the code ran; they are not tuned to results.
"""

from __future__ import annotations

import hashlib
import json
from functools import cache

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from warp_lab.metrics.alcubierre import AlcubierreCandidate, shape_function
from warp_lab.metrics.base import EvaluationGrid, MetricCandidate, MinkowskiCandidate
from warp_lab.metrics.generators import sample_candidate
from warp_lab.physics.ftl import evaluate_ftl
from warp_lab.physics.navigation import (
    NavigationConfig,
    build_lattice,
    earliest_arrival,
    edge_travel_time,
    lattice_arrival_times,
    stencil_directions,
)
from warp_lab.physics.scoring import score_candidate
from warp_lab.physics.validators import validate_candidate

I3 = np.eye(3)
ORIGIN = np.zeros(3)
PROBE = np.array([20.0, 0.0, 0.0])  # scoring's default probe: 2 * grid_half_extent along +x


class ConstantShiftCandidate(MetricCandidate):
    """Flat spacetime in sheared coordinates: N=1, gamma=I, beta=(-u,0,0) (no JAX twin on purpose)."""

    family = "test_constant_shift"

    def __init__(self, u: float):
        super().__init__({"u": u})

    def adm_at(self, coords):
        return 1.0, np.array([-self.params["u"], 0.0, 0.0]), np.eye(3)


def _oracle_arrival(v: float, radius: float = 1.0, sigma: float = 8.0, d: float = 20.0) -> float:
    """On-axis ray dx/dt = 1 + v f(|x - v t|) until x = d: the independent reference for A1-A3."""

    def rhs(t, x):
        return [1.0 + v * shape_function(abs(x[0] - v * t), radius, sigma)]

    def hit(t, x):
        return x[0] - d

    hit.terminal = True  # type: ignore[attr-defined]
    hit.direction = 1.0  # type: ignore[attr-defined]
    sol = solve_ivp(rhs, [0.0, 10.0 * d], [0.0], events=hit, rtol=1e-10, atol=1e-12, max_step=0.05)
    return float(sol.t_events[0][0])


@cache
def _alc(v: float, solver: str, spacing: float = 0.25, backward: bool = False):
    b = -PROBE if backward else PROBE
    cfg = NavigationConfig(spacing=spacing, solver=solver)  # type: ignore[arg-type]
    return earliest_arrival(AlcubierreCandidate({"v_s": v}), ORIGIN, b, cfg)


# --- L: local, exact algebra -------------------------------------------------------------------------


def test_L1_flat_edge_time_is_euclidean_length():
    dx = np.array([[1.0, 2.0, 2.0], [0.0, 0.0, 1.0], [-3.0, 0.0, 4.0]])
    assert np.allclose(edge_travel_time(1.0, np.zeros(3), I3, dx), [3.0, 1.0, 5.0], rtol=0, atol=1e-12)


def test_L2_supersonic_alcubierre_centre_only_allows_forward_motion():
    v = 2.0
    t = edge_travel_time(1.0, np.array([-v, 0, 0]), I3, np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0]]))
    assert t[0] == pytest.approx(1.0 / (1.0 + v), abs=1e-12)
    assert np.isinf(t[1]) and np.isinf(t[2])


def test_L3_subluminal_alcubierre_centre_both_directions():
    v = 0.5
    t = edge_travel_time(1.0, np.array([-v, 0, 0]), I3, np.array([[1.0, 0, 0], [-1.0, 0, 0]]))
    assert t == pytest.approx([1.0 / 1.5, 1.0 / 0.5], abs=1e-12)


def test_stencil_sizes():
    assert len(stencil_directions(1)) == 26 and len(stencil_directions(2)) == 98


# --- M: Minkowski ----------------------------------------------------------------------------------


def test_M1_flat_probe_ratio_is_one_aligned_and_tilted():
    cfg = NavigationConfig(spacing=0.5)
    flat = MinkowskiCandidate()
    assert earliest_arrival(flat, ORIGIN, PROBE, cfg).ratio == pytest.approx(1.0, abs=1e-9)
    tilted = 20.0 * np.array([1.0, 2.0, 2.0]) / 3.0
    assert earliest_arrival(flat, ORIGIN, tilted, cfg).ratio == pytest.approx(1.0, abs=1e-9)


def test_M2_flat_space_never_fakes_a_time_advance():
    cfg = NavigationConfig(spacing=0.5, pad=2.0, half_width=3.0)
    lat, times = lattice_arrival_times(MinkowskiCandidate(), ORIGIN, np.array([10.0, 0, 0]), cfg)
    rng = np.random.default_rng(1900)
    ni, nj, nk = lat.shape
    oi, oj, ok = lat.offset
    ratios = []
    while len(ratios) < 25:
        i, j, k = rng.integers(-oi, ni - oi), rng.integers(-oj, nj - oj), rng.integers(-ok, nk - ok)
        if (i, j, k) == (0, 0, 0):
            continue
        t = times[lat.node_id(int(i), int(j), int(k))]
        ratios.append(lat.h * np.linalg.norm([i, j, k]) / t)
    assert max(ratios) <= 1.0 + 1e-9
    assert min(ratios) >= 0.85


# --- A: Alcubierre against the ODE oracle --------------------------------------------------------------


def test_A1_supersonic_bubble_matches_oracle_and_exceeds_declared_modestly():
    res = _alc(2.0, "dijkstra")
    oracle = _oracle_arrival(2.0)
    assert abs(res.arrival_time - oracle) / oracle <= 0.05
    declared = evaluate_ftl(AlcubierreCandidate({"v_s": 2.0}), ORIGIN, PROBE).declared_velocity
    assert declared == 2.0
    assert 1.0 <= res.ratio / declared <= 1.12


def test_A2_subluminal_bubble_matches_oracle():
    res = _alc(0.5, "dijkstra")
    oracle = _oracle_arrival(0.5)
    assert abs(res.arrival_time - oracle) / oracle <= 0.03


def test_A3_mildly_supersonic_bubble_matches_oracle():
    res = _alc(1.5, "dijkstra")
    oracle = _oracle_arrival(1.5)
    assert abs(res.arrival_time - oracle) / oracle <= 0.05


def test_A5_backward_probe_is_not_an_advance():
    # Pre-registered as "a delay"; the lattice reports 0 (unreachable): see the limitation test below.
    assert _alc(2.0, "dijkstra", backward=True).ratio < 1.0


def test_A5b_known_limitation_lattice_misses_the_backward_target_the_continuum_reaches():
    """Pins a known false negative (PREREG_finding19 outcomes). If it starts failing because the lattice
    now finds the target, the limitation was fixed: update the docstring in navigation.py and this test."""

    def rhs(t, x):
        return [2.0 * shape_function(abs(x[0] - 2.0 * t), 1.0, 8.0) - 1.0]

    def hit(t, x):
        return x[0] + 20.0

    hit.terminal = True  # type: ignore[attr-defined]
    hit.direction = -1.0  # type: ignore[attr-defined]
    sol = solve_ivp(rhs, [0.0, 200.0], [0.0], events=hit, rtol=1e-10, atol=1e-12, max_step=0.05)
    assert len(sol.t_events[0]) == 1  # constructive: an on-axis ray does reach x = -20 ...
    assert 20.0 / sol.t_events[0][0] == pytest.approx(0.915, abs=0.005)  # ... with a ~9% delay
    res = _alc(2.0, "dijkstra", backward=True)
    assert not res.reachable and res.ratio == 0.0  # ... but the lattice does not find it


# --- C: documented limitation ----------------------------------------------------------------------


def test_C1_constant_shift_gives_one_plus_u_and_the_validator_rejects_it():
    cand = ConstantShiftCandidate(0.5)
    res = earliest_arrival(cand, ORIGIN, np.array([10.0, 0, 0]), NavigationConfig(spacing=0.5))
    assert res.ratio == pytest.approx(1.5, abs=1e-9)
    assert not validate_candidate(cand).passed  # not asymptotically flat: the guard the measure relies on


def test_unreachable_target_gives_ratio_zero():
    cand = ConstantShiftCandidate(-2.0)  # wind blows from +x faster than light: nothing reaches +x
    res = earliest_arrival(cand, ORIGIN, np.array([10.0, 0, 0]), NavigationConfig(spacing=0.5))
    assert not res.reachable and res.ratio == 0.0 and np.isinf(res.arrival_time)


def test_lattice_contains_target_node_exactly():
    lat = build_lattice(ORIGIN, np.array([3.0, 4.0, 0.0]), NavigationConfig(spacing=0.7))
    assert np.allclose(lat.positions[lat.target], [3.0, 4.0, 0.0], atol=1e-12)
    assert np.allclose(lat.positions[lat.source], ORIGIN, atol=1e-12)


# --- W: default behaviour unchanged ---------------------------------------------------------------


def _rounded(obj, digits: int = 10):
    """Floats rounded to ``digits`` significant digits, recursively (dicts, lists, tuples)."""
    if isinstance(obj, float):
        return float(f"{obj:.{digits}g}")
    if isinstance(obj, dict):
        return {k: _rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_rounded(v, digits) for v in obj]
    return obj


def _hash(obj) -> str:
    """Hash of the values rounded to 10 significant digits.

    These pins originally hashed the exact floats ("bit-identical"). After a NumPy 2.4.4 -> 2.5.4 and
    SciPy 1.17.1 -> 1.18.1 update, one field of one pinned candidate (`tidal_force_inside` of
    `proper_distance_shortcut`) moved by a relative 8e-16 with identical sampled parameters, so exact
    hashes fail on harmless library drift. Rounding to 10 significant digits still catches any
    behavioural change above ~1e-9 relative; the pins below were recomputed under the ORIGINAL library
    versions (so they still describe the original behaviour) and verified identical under the new ones.
    """
    return hashlib.sha256(json.dumps(_rounded(obj), sort_keys=True, default=repr).encode()).hexdigest()[:16]


PINS = {  # 10-significant-digit hashes of the unmodified tree's scores (the exact ones: PREREG_finding19.md)
    "alcubierre": "69b60003b39dc92d",
    "minkowski": "a7b36269705fa6de",
    "dynamic_pulse": "050445aa629a627b",
    "non_alcubierre_adm": "6ebc98d91c10b9fd",
    "proper_distance_shortcut": "3f6340977705b1cc",
}


def _pinned_candidates() -> dict[str, MetricCandidate]:
    cands: dict[str, MetricCandidate] = {
        "alcubierre": AlcubierreCandidate(),
        "minkowski": MinkowskiCandidate(),
    }
    for fam in ("dynamic_pulse", "non_alcubierre_adm", "proper_distance_shortcut"):
        cands[fam] = sample_candidate(fam, np.random.default_rng(1850))
    return cands


def test_W1_W2_default_scoring_is_bit_identical_and_declared_velocity_is_the_old_ratio():
    grid = EvaluationGrid(t=0.0, half_extent=10.0, n_per_axis=3)
    for name, cand in _pinned_candidates().items():
        score = score_candidate(cand, grid=grid)
        assert _hash(score.as_dict()) == PINS[name], name
        rep = score.ftl_report
        assert rep is not None and rep.measure == "declared" and rep.navigation is None
        assert rep.declared_velocity == rep.ftl_ratio  # bit-for-bit
    alc = score_candidate(AlcubierreCandidate(), grid=grid).ftl_report
    assert alc is not None and alc.ftl_ratio == 2.0 and alc.proper_time == 10.0
    assert alc.worst_ds2 == pytest.approx(-0.0025, rel=1e-9)  # was exact; library drift is last-bit
    mink = score_candidate(MinkowskiCandidate(), grid=grid)
    assert mink.effective_ftl_ratio == 0.0 and mink.ftl_report.ftl_ratio == 1.0  # type: ignore[union-attr]


def test_W3_navigation_measure_is_opt_in_and_feeds_effective_ratio():
    grid = EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3)
    cfg = NavigationConfig(spacing=0.5, pad=2.0, half_width=2.0)
    mink = score_candidate(MinkowskiCandidate(), grid=grid, ftl_measure="navigation", ftl_navigation=cfg)
    # (declared mode gives 0.0 for the same candidate)
    assert mink.effective_ftl_ratio == pytest.approx(1.0, abs=1e-9)
    rep = mink.ftl_report
    assert rep is not None and rep.measure == "navigation" and rep.navigation is not None
    assert rep.declared_velocity == 1.0  # old value kept
    alc = score_candidate(AlcubierreCandidate(), grid=grid, ftl_measure="navigation", ftl_navigation=cfg)
    assert alc.ftl_report is not None and alc.ftl_report.declared_velocity == 2.0
    assert alc.effective_ftl_ratio == alc.ftl_report.navigation.ratio  # type: ignore[union-attr]
    assert alc.effective_ftl_ratio > 1.0


def test_unknown_measure_is_rejected():
    with pytest.raises(ValueError):
        evaluate_ftl(MinkowskiCandidate(), ORIGIN, PROBE, measure="bogus")


# --- G: JAX / GPU-capable solver (runs on whatever platform JAX is configured for; CPU by default) ------


@pytest.fixture(scope="module")
def jax_mod():
    return pytest.importorskip("jax")


def test_G1_jax_matches_dijkstra_in_flat_space(jax_mod):
    cfg_d = NavigationConfig(spacing=0.5, pad=2.0, half_width=2.0)
    cfg_j = NavigationConfig(spacing=0.5, pad=2.0, half_width=2.0, solver="jax")
    flat = MinkowskiCandidate()
    for b in (np.array([10.0, 0.0, 0.0]), 10.0 * np.array([1.0, 2.0, 2.0]) / 3.0):
        d, j = earliest_arrival(flat, ORIGIN, b, cfg_d), earliest_arrival(flat, ORIGIN, b, cfg_j)
        assert j.arrival_time == pytest.approx(d.arrival_time, abs=1e-12)
        assert j.converged


@pytest.mark.parametrize("v,tol", [(2.0, 0.05), (0.5, 0.03), (1.5, 0.05)])
def test_G2_G3_G4_jax_agrees_with_dijkstra_and_oracle(jax_mod, v, tol):
    j, d = _alc(v, "jax"), _alc(v, "dijkstra")
    assert abs(j.arrival_time - d.arrival_time) / d.arrival_time <= 0.01
    oracle = _oracle_arrival(v)
    assert abs(j.arrival_time - oracle) / oracle <= tol
    assert j.converged and j.sweeps <= 4 * round(PROBE[0] / j.spacing + 2 * 3.0 / j.spacing + 1)


def test_G6_jax_stays_on_cpu_without_opt_in_and_reports_device(jax_mod):
    import os

    if os.environ.get("JAX_PLATFORMS") or os.environ.get("WARP_LAB_JAX_PLATFORMS"):
        pytest.skip("platform explicitly configured by the user")
    cfg = NavigationConfig(spacing=0.5, pad=1.0, half_width=1.0, solver="jax")
    res = earliest_arrival(MinkowskiCandidate(), ORIGIN, np.array([4.0, 0, 0]), cfg)
    assert res.device == "cpu" and res.solver == "jax"


def test_auto_solver_uses_jax_when_a_twin_exists_and_falls_back_otherwise(jax_mod):
    cfg = NavigationConfig(spacing=0.5, pad=1.0, half_width=1.0, solver="auto")
    b = np.array([4.0, 0, 0])
    assert earliest_arrival(MinkowskiCandidate(), ORIGIN, b, cfg).solver == "jax"
    assert earliest_arrival(ConstantShiftCandidate(0.5), ORIGIN, b, cfg).solver == "dijkstra"


def test_jax_solver_rejects_candidates_without_a_twin(jax_mod):
    cfg = NavigationConfig(spacing=0.5, pad=1.0, half_width=1.0, solver="jax")
    with pytest.raises(NotImplementedError):
        earliest_arrival(ConstantShiftCandidate(0.5), ORIGIN, np.array([4.0, 0, 0]), cfg)
