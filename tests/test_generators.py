"""Required test 4: 'ADM generator produces positive-definite spatial
metric.' Extended across many random draws and all 9 candidate families."""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.non_alcubierre import NonAlcubierreADMCandidate
from warp_lab.physics.validators import check_spatial_positive_definite


def test_non_alcubierre_spatial_metric_is_always_positive_definite(rng):
    for _ in range(50):
        params = {
            "spatial_l_params": rng.uniform(-5, 5, size=6).tolist(),
            "spatial_bump_center": rng.uniform(-3, 3, size=3).tolist(),
            "spatial_bump_width": float(rng.uniform(0.3, 4.0)),
        }
        cand = NonAlcubierreADMCandidate(params)
        for coords in rng.uniform(-5, 5, size=(5, 4)):
            _alpha, _beta, gamma = cand.adm_at(coords)
            assert check_spatial_positive_definite(gamma).passed, (params, coords, gamma)


def test_all_families_generate_symmetric_finite_metrics(rng):
    for family in FAMILIES:
        for _ in range(5):
            cand = sample_candidate(family, rng)
            for coords in [np.zeros(4), rng.uniform(-3, 3, size=4)]:
                g = cand.metric_at(coords)
                assert g.shape == (4, 4)
                assert np.all(np.isfinite(g)), family
                assert np.allclose(g, g.T, atol=1e-8), family


def test_family_labels_are_set_correctly(rng):
    for family in FAMILIES:
        cand = sample_candidate(family, rng)
        assert cand.family == family
