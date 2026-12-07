"""Required test 7: 'Novelty archive gives higher novelty to behaviorally
different candidates.'"""

from __future__ import annotations

import numpy as np

from warp_lab.search.novelty import NoveltyArchive


def test_first_candidate_is_maximally_novel():
    archive = NoveltyArchive(k=3)
    assert archive.novelty(np.array([1.0, 2.0, 3.0])) == 1.0


def test_similar_candidates_score_lower_novelty_than_different_ones():
    archive = NoveltyArchive(k=3)
    rng = np.random.default_rng(0)

    # Fill the archive with a tight cluster around the origin.
    cluster_center = np.zeros(6)
    for _ in range(20):
        archive.add(cluster_center + rng.normal(scale=0.05, size=6))

    near_vector = cluster_center + rng.normal(scale=0.05, size=6)
    far_vector = cluster_center + np.array([50.0, 50.0, 0.0, 0.0, 0.0, 0.0])

    novelty_near = archive.novelty(near_vector)
    novelty_far = archive.novelty(far_vector)

    assert novelty_far > novelty_near


def test_descriptor_based_novelty_ranks_alcubierre_clones_low(rng):
    """Sanity-check the actual descriptor pipeline (not just the archive
    math): many near-identical Alcubierre candidates should look far less
    novel to each other than a structurally different family."""
    from warp_lab.metrics.alcubierre import AlcubierreCandidate
    from warp_lab.metrics.base import EvaluationGrid
    from warp_lab.metrics.descriptors import compute_descriptors
    from warp_lab.metrics.non_alcubierre import DynamicPulseCandidate

    grid = EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3)
    archive = NoveltyArchive(k=3)

    alcubierre_novelties = []
    for v_s in [1.8, 1.9, 2.0, 2.1, 2.2, 2.3]:
        cand = AlcubierreCandidate({"v_s": v_s, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0})
        d = compute_descriptors(cand, grid=grid)
        alcubierre_novelties.append(archive.novelty(d.vector))
        archive.add(d.vector)

    different = DynamicPulseCandidate(
        {"amplitude": 0.9, "axis": "z", "spatial_center": [0, 0, 0], "spatial_width": 1.0,
         "t_center": 0.0, "t_width": 1.0}
    )
    d_different = compute_descriptors(different, grid=grid)
    novelty_of_different = archive.novelty(d_different.vector)

    # The last (most settled) Alcubierre clone's novelty should be lower
    # than a structurally different family scored against the same archive.
    assert novelty_of_different > alcubierre_novelties[-1]
