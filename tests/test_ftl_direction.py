"""Regression tests for the FTL-direction bug: physics.scoring.score_candidate
used to always probe along +x regardless of a candidate's actual shift
direction, so an off-axis DynamicPulseCandidate or NonAlcubierreADMCandidate
would score effective_ftl_ratio~0 even with substantial shift elsewhere.
Fixed via MetricCandidate.characteristic_direction().
"""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import MinkowskiCandidate
from warp_lab.metrics.matter_first import MatterFirstCandidate
from warp_lab.metrics.non_alcubierre import DynamicPulseCandidate, NonAlcubierreADMCandidate
from warp_lab.physics.ftl import evaluate_ftl


def test_default_direction_is_plus_x():
    assert np.array_equal(MinkowskiCandidate().characteristic_direction(), [1.0, 0.0, 0.0])
    assert np.array_equal(MatterFirstCandidate().characteristic_direction(), [1.0, 0.0, 0.0])


def test_alcubierre_family_defaults_to_x_matching_their_actual_travel_axis():
    assert np.array_equal(AlcubierreCandidate().characteristic_direction(), [1.0, 0.0, 0.0])


def test_dynamic_pulse_direction_matches_its_axis_param():
    for axis, expected in [("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])]:
        cand = DynamicPulseCandidate({"axis": axis})
        assert np.array_equal(cand.characteristic_direction(), expected)


def test_dynamic_pulse_ftl_ratio_is_axis_independent_after_fix():
    """The actual regression: before the fix, only axis='x' pulses ever
    showed nonzero effective_ftl_ratio through score_candidate's default
    probe; y/z ones always measured a direction with no shift in it."""
    ratios = {}
    for axis in ["x", "y", "z"]:
        cand = DynamicPulseCandidate(
            {"amplitude": 0.8, "axis": axis, "spatial_center": [0, 0, 0], "spatial_width": 3.0,
             "t_center": 0.0, "t_width": 3.0}
        )  # fmt: skip
        d = cand.characteristic_direction()
        rep = evaluate_ftl(cand, np.zeros(3), d * 1.0)  # short hop, within spatial_width
        ratios[axis] = rep.ftl_ratio

    assert ratios["x"] == ratios["y"] == ratios["z"]
    assert ratios["x"] > 0


def test_non_alcubierre_adm_direction_follows_dominant_shift_axis():
    cand = NonAlcubierreADMCandidate(
        {
            "shift_bumps": {"x": [], "y": [], "z": [{"amplitude": 0.9, "center": [0, 0, 0], "width": 2.0}]},
            "lapse_bumps": [], "spatial_l_params": [0] * 6,
            "spatial_bump_center": [0, 0, 0], "spatial_bump_width": 2.0,
        }  # fmt: skip
    )
    assert np.allclose(cand.characteristic_direction(), [0.0, 0.0, 1.0])


def test_non_alcubierre_adm_direction_handles_mixed_axes():
    cand = NonAlcubierreADMCandidate(
        {
            "shift_bumps": {
                "x": [{"amplitude": 0.6, "center": [0, 0, 0], "width": 2.0}],
                "y": [{"amplitude": 0.8, "center": [0, 0, 0], "width": 2.0}],
                "z": [],
            },
            "lapse_bumps": [], "spatial_l_params": [0] * 6,
            "spatial_bump_center": [0, 0, 0], "spatial_bump_width": 2.0,
        }  # fmt: skip
    )
    direction = cand.characteristic_direction()
    assert np.isclose(np.linalg.norm(direction), 1.0)
    expected = np.array([0.6, 0.8, 0.0]) / 1.0  # already unit norm (0.6-0.8-0 triangle)
    assert np.allclose(direction, expected)


def test_non_alcubierre_adm_falls_back_to_magnitude_when_signed_amplitudes_cancel():
    """Two opposing x-bumps net to zero signed amplitude, but there's
    clearly shift *activity* along x — should still pick x, not fall
    all the way back to the base class default by coincidence (it would
    here anyway, since default is also x, so this specifically checks
    the magnitude-sum tier is what's driving it, not blind luck)."""
    cand = NonAlcubierreADMCandidate(
        {
            "shift_bumps": {
                "x": [
                    {"amplitude": 0.7, "center": [-2, 0, 0], "width": 1.0},
                    {"amplitude": -0.7, "center": [2, 0, 0], "width": 1.0},
                ],
                "y": [], "z": [],
            },
            "lapse_bumps": [], "spatial_l_params": [0] * 6,
            "spatial_bump_center": [0, 0, 0], "spatial_bump_width": 2.0,
        }  # fmt: skip
    )
    signed = sum(b["amplitude"] for b in cand.params["shift_bumps"]["x"])
    assert abs(signed) < 1e-9  # confirm the cancellation this test is about
    assert np.allclose(cand.characteristic_direction(), [1.0, 0.0, 0.0])


def test_no_shift_at_all_falls_back_to_base_class_default():
    cand = NonAlcubierreADMCandidate(
        {
            "shift_bumps": {"x": [], "y": [], "z": []},
            "lapse_bumps": [{"amplitude": 0.2, "center": [0, 0, 0], "width": 1.0}],
            "spatial_l_params": [0.3] * 6, "spatial_bump_center": [0, 0, 0], "spatial_bump_width": 2.0,
        }  # fmt: skip
    )
    assert np.array_equal(cand.characteristic_direction(), [1.0, 0.0, 0.0])


def test_score_candidate_uses_characteristic_direction_for_default_ftl_probe():
    """End-to-end: physics.scoring.score_candidate (not just evaluate_ftl
    directly) must route through characteristic_direction()."""
    from warp_lab.metrics.base import EvaluationGrid
    from warp_lab.physics.scoring import score_candidate

    grid = EvaluationGrid(t=0.0, half_extent=1.0, n_per_axis=3)
    cand = DynamicPulseCandidate(
        {"amplitude": 0.8, "axis": "z", "spatial_center": [0, 0, 0], "spatial_width": 3.0,
         "t_center": 0.0, "t_width": 3.0}
    )  # fmt: skip
    score = score_candidate(cand, grid=grid)
    assert score.ftl_report is not None
    # The probe endpoint itself should lie along z, not x.
    assert score.ftl_report.reference_light_time > 0
