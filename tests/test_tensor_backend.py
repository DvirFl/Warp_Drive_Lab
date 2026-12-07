"""Tensor backend selection (tensors/backend.py): numeric / autodiff / auto."""

from __future__ import annotations

import subprocess
import sys
import threading

import numpy as np
import pytest

from warp_lab.config import settings
from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import FAMILIES, EvaluationGrid
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.literature import NatarioCandidate, VanDenBroeckCandidate
from warp_lab.physics.scoring import score_candidate
from warp_lab.tensors import backend as bk
from warp_lab.tensors import numeric
from warp_lab.tensors.backend import TensorBackend, current_backend, engine_for, use_backend

jax = pytest.importorskip("jax")
from warp_lab.tensors import autodiff  # noqa: E402

GRID = EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3)


# --- resolution -------------------------------------------------------------------------------


def test_default_is_numeric_and_override_nests_and_restores():
    assert settings.tensor_backend == "numeric" and current_backend() is TensorBackend.numeric
    with use_backend("autodiff"):
        assert current_backend() is TensorBackend.autodiff
        with use_backend(TensorBackend.auto):
            assert current_backend() is TensorBackend.auto
        with use_backend(None):  # None leaves the enclosing choice alone
            assert current_backend() is TensorBackend.autodiff
        assert current_backend() is TensorBackend.autodiff
    assert current_backend() is TensorBackend.numeric


def test_override_restores_even_if_the_body_raises():
    with pytest.raises(RuntimeError), use_backend("auto"):
        raise RuntimeError("boom")
    assert current_backend() is TensorBackend.numeric


def test_settings_value_is_used_when_there_is_no_override(monkeypatch):
    monkeypatch.setattr(settings, "tensor_backend", "auto")
    assert current_backend() is TensorBackend.auto
    with use_backend("numeric"):  # override beats settings
        assert current_backend() is TensorBackend.numeric


def test_unknown_backend_name_is_rejected():
    with pytest.raises(ValueError), use_backend("fortran"):
        pass


def test_override_is_isolated_between_threads():
    """A ContextVar: one request choosing autodiff must not flip another's engine."""
    seen: dict[str, TensorBackend] = {}
    started, release = threading.Event(), threading.Event()

    def worker() -> None:
        with use_backend("autodiff"):
            seen["worker"] = current_backend()
            started.set()
            release.wait(timeout=10)

    t = threading.Thread(target=worker)
    t.start()
    assert started.wait(timeout=10)
    seen["main_while_worker_inside"] = current_backend()
    release.set()
    t.join()
    assert seen == {"worker": TensorBackend.autodiff, "main_while_worker_inside": TensorBackend.numeric}


# --- engine choice per candidate ------------------------------------------------------------


@pytest.mark.parametrize("cand", [AlcubierreCandidate(), NatarioCandidate(), VanDenBroeckCandidate()])
def test_autodiff_and_auto_pick_autodiff_for_candidates_with_a_twin(cand):
    for mode in ("autodiff", "auto"):
        with use_backend(mode):
            assert engine_for(cand) is autodiff
    assert engine_for(cand) is numeric  # default


def test_auto_falls_back_to_numeric_but_strict_autodiff_refuses_without_a_twin(over_capacity):
    with use_backend("auto"):
        assert engine_for(over_capacity) is numeric
    with use_backend("autodiff"), pytest.raises(NotImplementedError, match="NonAlcubierreADMCandidate.*auto"):
        engine_for(over_capacity)


def test_missing_jax_degrades_auto_and_makes_strict_autodiff_actionable(monkeypatch):
    monkeypatch.setattr(bk, "jax_available", lambda: False)
    with use_backend("auto"):
        assert engine_for(AlcubierreCandidate()) is numeric
    with use_backend("autodiff"), pytest.raises(ImportError, match=r"\.\[jax\]"):
        engine_for(AlcubierreCandidate())


# --- through the scorer ------------------------------------------------------------------------

FIELDS = (
    "negative_energy_integral",
    "total_abs_energy",
    "curvature_max",
    "effective_ftl_ratio",
    "horizon_penalty",
)


@pytest.mark.parametrize("cand", [AlcubierreCandidate(), NatarioCandidate(), VanDenBroeckCandidate()])
def test_score_candidate_agrees_across_engines_and_restores_the_ambient_choice(cand):
    """Measured on an importance grid (125 pts): integrals/maxima agree to 1e-6..1e-5 (the FD error)."""
    from warp_lab.metrics.sampling import ImportanceGridSpec

    grid = ImportanceGridSpec(half_extent=3.0, n_points=64, seed=1)
    a = score_candidate(cand, grid=grid, backend="numeric")
    b = score_candidate(cand, grid=grid, backend="autodiff")
    assert a.is_valid and b.is_valid
    for f in FIELDS:
        assert getattr(b, f) == pytest.approx(getattr(a, f), rel=1e-4, abs=1e-12), f
    assert current_backend() is TensorBackend.numeric  # per-call override did not leak


def test_auto_on_an_unsupported_candidate_is_exactly_the_numeric_result(over_capacity):
    a = score_candidate(over_capacity, grid=GRID, backend="numeric")
    b = score_candidate(over_capacity, grid=GRID, backend="auto")
    for f in FIELDS:
        assert getattr(b, f) == getattr(a, f), f


def test_strict_autodiff_scoring_of_an_unsupported_candidate_raises(over_capacity):
    with pytest.raises(NotImplementedError):
        score_candidate(over_capacity, grid=GRID, backend="autodiff")


def test_autodiff_sees_what_finite_differences_cannot_in_a_near_flat_region():
    """Van Den Broeck's interior tidal force is ~5e-9; FD reports 2e-8, its roundoff floor."""
    from warp_lab.metrics.sampling import ImportanceGridSpec

    grid = ImportanceGridSpec(half_extent=3.0, n_points=125, seed=1)
    cand = VanDenBroeckCandidate()
    fd = score_candidate(cand, grid=grid, backend="numeric").tidal_force_inside
    ad = score_candidate(cand, grid=grid, backend="autodiff").tidal_force_inside
    assert fd > 2 * ad  # FD overstates by its noise floor
    assert ad == pytest.approx(5.3e-9, rel=0.2)


def test_run_search_applies_the_backend_to_the_whole_search(session):
    from warp_lab.search.dispatch import SearchMode, run_search

    seen: list[TensorBackend] = []
    real = autodiff.evaluate_point

    def spy(c, x, h=None):
        seen.append(current_backend())
        return real(c, x, h)

    autodiff.evaluate_point = spy  # type: ignore[assignment]
    try:
        families = ("alcubierre_benchmark",)
        run_search(session, SearchMode.random, 3, families, grid=GRID, seed=1, backend="autodiff")
    finally:
        autodiff.evaluate_point = real  # type: ignore[assignment]
    assert seen and set(seen) == {TensorBackend.autodiff}
    assert current_backend() is TensorBackend.numeric


# --- optional dependency stays optional ----------------------------------------------------------


def test_default_scoring_never_loads_jax():
    code = (
        "import sys; from warp_lab.metrics.alcubierre import AlcubierreCandidate; "
        "from warp_lab.metrics.base import EvaluationGrid; "
        "from warp_lab.physics.scoring import score_candidate; "
        "s = score_candidate(AlcubierreCandidate(), grid=EvaluationGrid(0.0, 3.0, 3), skip_ftl=True); "
        "sys.exit(1 if 'jax' in sys.modules or not s.is_valid else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr



# --- every generator family now has a twin ----------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_scores_the_same_on_both_engines(family):
    """Measured (uniform 3^3 grid, 1 random candidate per family): worst relative difference over six
    score fields <= 1.2e-4 (Alcubierre's FD error at a sharp random sigma), ~1e-7 for bump families."""
    cand = sample_candidate(family, np.random.default_rng(11))
    a = score_candidate(cand, grid=GRID, backend="numeric")
    b = score_candidate(cand, grid=GRID, backend="autodiff")
    assert a.is_valid == b.is_valid
    for f in (*FIELDS, "tidal_force_inside"):
        assert getattr(b, f) == pytest.approx(getattr(a, f), rel=1e-3, abs=1e-9), f


def test_strict_autodiff_is_accepted_for_every_generator_family():
    from warp_lab.search.dispatch import backend_error

    assert backend_error("autodiff", FAMILIES) is None


def test_engine_for_picks_autodiff_for_every_family():
    rng = np.random.default_rng(0)
    with use_backend("autodiff"):
        assert all(engine_for(sample_candidate(f, rng)) is autodiff for f in FAMILIES)
