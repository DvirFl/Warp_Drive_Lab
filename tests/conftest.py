from __future__ import annotations

import numpy as np
import pytest
from sqlmodel import Session, SQLModel, create_engine

from warp_lab.metrics.base import EvaluationGrid


@pytest.fixture
def session():
    """A fresh in-memory SQLite DB per test — isolated from the real
    data/warp_lab.db file and from other tests."""
    from warp_lab.db import models  # noqa: F401  (registers tables on SQLModel.metadata)

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


@pytest.fixture
def small_grid() -> EvaluationGrid:
    """A coarse, fast grid for tests that need `score_candidate` but don't
    care about grid resolution."""
    return EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20260910)


@pytest.fixture
def over_capacity():
    """A NonAlcubierre candidate with more bumps (9) on one axis than the JAX twin's padded slots (8):
    valid for finite differences, but no JAX twin can represent it."""
    from warp_lab.metrics.non_alcubierre import NonAlcubierreADMCandidate

    bumps = [{"amplitude": 0.01, "center": [0.1 * i, 0.0, 0.0], "width": 1.0} for i in range(9)]
    return NonAlcubierreADMCandidate({"shift_bumps": {"x": bumps, "y": [], "z": []}})


@pytest.fixture
def no_pulse_twin():
    """Temporarily remove DynamicPulseCandidate's JAX twin, so family-level 'unsupported' paths
    (CLI/API/UI rejecting strict autodiff) stay testable now that every generator family has a twin."""
    pytest.importorskip("jax")
    from warp_lab.metrics.non_alcubierre import DynamicPulseCandidate
    from warp_lab.tensors import autodiff

    removed = autodiff._REGISTRY.pop(DynamicPulseCandidate)
    try:
        yield
    finally:
        autodiff._REGISTRY[DynamicPulseCandidate] = removed


@pytest.fixture(scope="session", autouse=True)
def real_database_is_untouched():
    """Fail the run if any test modifies (or creates) the project's real database file.

    The CLI/UI/API use a module-level engine bound to ``settings.database_url``; a test that runs a real
    command without swapping that engine writes into ``data/warp_lab.db``, which ships with the project. This
    happened twice (tests/test_ui.py, tests/test_rescore.py) and was only noticed by a manual hash check.
    """
    import hashlib
    from pathlib import Path

    from warp_lab.config import settings

    url = settings.database_url
    path = Path(url.removeprefix("sqlite:///")) if url.startswith("sqlite:///") else None

    def digest() -> str | None:
        return hashlib.md5(path.read_bytes()).hexdigest() if path is not None and path.exists() else None

    before = digest()
    yield
    after = digest()
    assert after == before, (
        f"the test session modified the real database {path} ({before} -> {after}); "
        "a test is running real CLI/API/UI code without isolating the engine "
        "(see tests/test_cli.py::isolated_db)"
    )
