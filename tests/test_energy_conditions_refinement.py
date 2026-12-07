"""Tests for the optimize=True local-refinement path in
evaluate_energy_conditions (refine_nec_min / refine_wec_min).

test_refined_wec_is_never_worse_than_coarse is a regression test: an
earlier version capped the refinement's speed search at
0.999*max_speed while the coarse scan samples v=max_speed exactly, so
the coarse-best point (often right at the v=max_speed boundary, since
boosted observers see an amplified energy density) was literally
unreachable from the refinement's own starting point — "refined" WEC
minima could come back *less* negative (a worse, falsely optimistic
bound) than the coarse sample. Found by reproducing every numeric claim
in a handoff summary rather than trusting it from memory. Fixed by using
the same inclusive [0, max_speed] bound in both, plus a min() safety net
in evaluate_energy_conditions so a refinement can never report worse
than its own starting point regardless of root cause.
"""

from __future__ import annotations

import numpy as np
import pytest

from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.physics.energy_conditions import evaluate_energy_conditions, refine_wec_min
from warp_lab.tensors.numeric import evaluate_point

WALL_COORDS = np.array([0.0, 0.95, 0.0, 0.0])  # near the Alcubierre wall: strong NEC/WEC violation


def _wall_point():
    cand = AlcubierreCandidate({"v_s": 2.0, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0})
    return evaluate_point(cand, WALL_COORDS)


def test_refined_nec_is_never_worse_than_coarse():
    pe = _wall_point()
    coarse = evaluate_energy_conditions(pe.stress_energy, pe.g, optimize=False)
    refined = evaluate_energy_conditions(pe.stress_energy, pe.g, optimize=True)
    assert refined.nec_min <= coarse.nec_min + 1e-9


def test_refined_wec_is_never_worse_than_coarse():
    """The actual regression this file exists for."""
    pe = _wall_point()
    coarse = evaluate_energy_conditions(pe.stress_energy, pe.g, optimize=False)
    refined = evaluate_energy_conditions(pe.stress_energy, pe.g, optimize=True)
    assert refined.wec_min <= coarse.wec_min + 1e-9


def test_refine_wec_min_can_reach_exactly_max_speed():
    """Direct check on the root cause: the refinement's speed bound must
    include max_speed itself, not stop just short of it."""
    pe = _wall_point()
    tetrad_e0 = np.array([1.0, 0.0, 0.0, 0.0])  # doesn't need to be the true tetrad for this bound check
    max_speed = 0.9
    _value, _direction, v = refine_wec_min(
        pe.stress_energy, tetrad_e0, np.eye(4)[:, :3], max_speed,
        initial_direction=np.array([1.0, 0.0, 0.0]), initial_speed=max_speed,
    )  # fmt: skip
    assert v <= max_speed
    assert v > max_speed - 1e-6  # not artificially capped below max_speed


def test_evaluate_energy_conditions_rejects_invalid_max_speed():
    pe = _wall_point()
    with pytest.raises(ValueError, match="max_speed"):
        evaluate_energy_conditions(pe.stress_energy, pe.g, max_speed=1.0)
    with pytest.raises(ValueError, match="max_speed"):
        evaluate_energy_conditions(pe.stress_energy, pe.g, max_speed=-0.1)


def test_refined_flag_set_correctly():
    pe = _wall_point()
    assert evaluate_energy_conditions(pe.stress_energy, pe.g, optimize=False).refined is False
    assert evaluate_energy_conditions(pe.stress_energy, pe.g, optimize=True).refined is True


def test_refinement_agrees_with_coarse_on_a_trivial_flat_point():
    """Sanity check away from the interesting case: on flat space (T=0),
    refinement shouldn't do anything strange — everything should stay
    at exactly zero."""
    flat_g = np.diag([-1.0, 1.0, 1.0, 1.0])
    flat_t = np.zeros((4, 4))
    coarse = evaluate_energy_conditions(flat_t, flat_g, optimize=False)
    refined = evaluate_energy_conditions(flat_t, flat_g, optimize=True)
    assert coarse.nec_min == 0.0
    assert abs(refined.nec_min) < 1e-9
    assert abs(refined.wec_min) < 1e-9
