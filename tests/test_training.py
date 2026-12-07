"""Tests for training/: featurizer determinism/shape, dataset building
from the DB, surrogate fit/predict/save-load, and the prefilter demo."""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.base import FAMILIES, EvaluationGrid
from warp_lab.metrics.generators import sample_candidate
from warp_lab.physics.scoring import score_candidate
from warp_lab.training.features import N_FEATURES, featurize_params


def test_featurize_params_correct_shape_for_every_family(rng):
    for family in FAMILIES:
        cand = sample_candidate(family, rng)
        vec = featurize_params(family, cand.params)
        assert vec.shape == (N_FEATURES,)
        assert np.all(np.isfinite(vec))


def test_featurize_params_is_deterministic():
    params = {"v_s": 2.0, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0}
    v1 = featurize_params("alcubierre_benchmark", params)
    v2 = featurize_params("alcubierre_benchmark", params)
    assert np.array_equal(v1, v2)


def test_featurize_params_onehot_matches_family(rng):
    from warp_lab.training.features import FEATURE_NAMES

    idx = FEATURE_NAMES.index("family=minkowski")
    vec = featurize_params("minkowski", {})
    assert vec[idx] == 1.0
    assert np.sum(vec) == 1.0  # minkowski has no other params to populate


def test_build_training_dataset_from_db(session, small_grid):
    from warp_lab.db.repositories import save_candidate_with_score
    from warp_lab.training.dataset import build_training_dataset

    for v_s in [1.5, 2.0, 2.5, 3.0]:
        cand = sample_candidate("alcubierre_benchmark", np.random.default_rng(0))
        cand.params["v_s"] = v_s
        score = score_candidate(cand, grid=small_grid)
        save_candidate_with_score(session, cand, score)

    dataset = build_training_dataset(session)
    assert dataset.x.shape == (4, N_FEATURES)
    assert dataset.y.shape[0] == 4
    assert len(dataset.candidate_ids) == 4


def test_build_training_dataset_skips_literature_candidates(session, small_grid):
    """Regression test: a literature reference candidate (family not in
    FAMILIES) used to crash featurize_params with 'x not in tuple' when
    it coexisted in the DB with generated candidates — found via
    tests/test_cli.py chaining ingest-literature then train-surrogate."""
    from warp_lab.db.repositories import save_candidate_with_score
    from warp_lab.ingestion.loader import score_and_store_implemented
    from warp_lab.training.dataset import build_training_dataset

    # A normal generative candidate...
    cand = sample_candidate("alcubierre_benchmark", np.random.default_rng(0))
    score = score_candidate(cand, grid=small_grid)
    save_candidate_with_score(session, cand, score)

    # ...alongside literature reference candidates (family not in FAMILIES).
    score_and_store_implemented(session, grid=small_grid)

    dataset = build_training_dataset(session)  # must not raise
    assert dataset.n_skipped_non_generative == 2  # natario_2002 + van_den_broeck_1999
    assert dataset.x.shape[0] == 1  # only the generative candidate featurized


def test_build_training_dataset_empty_db_returns_empty_arrays(session):
    from warp_lab.training.dataset import build_training_dataset

    dataset = build_training_dataset(session)
    assert dataset.x.shape == (0, N_FEATURES)
    assert dataset.y.shape[0] == 0


def _synthetic_dataset(n: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, N_FEATURES))
    # y is a simple, learnable linear function of a few features + noise.
    y1 = 3.0 * x[:, 0] - 2.0 * x[:, 1] + rng.normal(scale=0.05, size=n)
    y2 = x[:, 2] ** 2 + rng.normal(scale=0.05, size=n)
    return x, np.stack([y1, y2], axis=1)


def test_surrogate_fit_predict_roundtrip():
    from warp_lab.training.features import FEATURE_NAMES
    from warp_lab.training.surrogate import SurrogateModel

    x, y = _synthetic_dataset(n=40)
    model = SurrogateModel(("target_a", "target_b"), FEATURE_NAMES, n_estimators=50)
    metrics = model.fit(x, y, random_state=0)

    assert set(metrics) == {"target_a", "target_b"}
    assert metrics["target_a"].n_test == 8  # 20% of 40
    assert metrics["target_a"].r2_test is not None
    assert metrics["target_a"].r2_test > 0.5  # should learn this easy synthetic signal

    preds = model.predict(x)
    assert preds["target_a"].shape == (40,)


def test_surrogate_handles_small_dataset_without_crashing():
    from warp_lab.training.features import FEATURE_NAMES
    from warp_lab.training.surrogate import SurrogateModel

    x, y = _synthetic_dataset(n=5)
    model = SurrogateModel(("target_a",), FEATURE_NAMES, n_estimators=10)
    metrics = model.fit(x, y)
    assert metrics["target_a"].mae_test is None
    assert metrics["target_a"].r2_test is None
    assert metrics["target_a"].n_train == 5


def test_surrogate_save_and_load_roundtrip(tmp_path):
    from warp_lab.training.features import FEATURE_NAMES
    from warp_lab.training.surrogate import SurrogateModel

    x, y = _synthetic_dataset(n=30)
    model = SurrogateModel(("target_a", "target_b"), FEATURE_NAMES, n_estimators=20)
    model.fit(x, y)

    path = tmp_path / "surrogate.joblib"
    model.save(path)
    loaded = SurrogateModel.load(path)

    original_pred = model.predict(x)["target_a"]
    loaded_pred = loaded.predict(x)["target_a"]
    assert np.allclose(original_pred, loaded_pred)


def test_feature_importances_returns_named_features():
    from warp_lab.training.features import FEATURE_NAMES
    from warp_lab.training.surrogate import SurrogateModel

    x, y = _synthetic_dataset(n=40)
    model = SurrogateModel(("target_a",), FEATURE_NAMES, n_estimators=30)
    model.fit(x, y)

    top = model.feature_importances("target_a", top_k=5)
    assert len(top) == 5
    names = [name for name, _ in top]
    assert "feature_0" not in names  # names should be real, not fallback indices
    # The synthetic target_a is 3*x0 - 2*x1 + noise, so x0/x1 should dominate.
    assert FEATURE_NAMES[0] in names or FEATURE_NAMES[1] in names


def test_prefilter_demo_runs_and_reports_sane_values():
    from warp_lab.training.features import FEATURE_NAMES
    from warp_lab.training.prefilter import run_prefilter_demo
    from warp_lab.training.surrogate import SurrogateModel

    # A surrogate trained on real (small, fast) candidate data, then asked
    # to prefilter a small fresh batch end to end.
    grid = EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3)
    rng = np.random.default_rng(1)
    train_candidates = [sample_candidate(FAMILIES[i % len(FAMILIES)], rng) for i in range(20)]
    train_scores = [score_candidate(c, grid=grid) for c in train_candidates]
    x = np.stack([featurize_params(c.family, c.params) for c in train_candidates])
    y = np.array([[s.effective_ftl_ratio] for s in train_scores])

    model = SurrogateModel(("effective_ftl_ratio",), FEATURE_NAMES, n_estimators=20)
    model.fit(x, y)

    result = run_prefilter_demo(model, n_generated=15, top_k=5, seed=2, grid=grid)
    assert result.n_generated == 15
    assert len(result.predicted_top_ids) == 5
    assert len(result.true_top_ids) == 5
    assert 0.0 <= result.recall_at_k <= 1.0
