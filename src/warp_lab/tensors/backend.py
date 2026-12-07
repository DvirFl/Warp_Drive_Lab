"""Which tensor engine scoring uses: finite differences, JAX autodiff, or automatic.

``numeric`` (default) works for every candidate. ``autodiff`` has exact
derivatives but only for candidates with a registered JAX twin (see
``tensors.autodiff``) and needs the optional ``jax`` extra. ``auto`` uses
autodiff where it can and quietly falls back to finite differences otherwise,
which is what a mixed-family search wants.

Resolution order: :func:`use_backend` context override, else
``settings.tensor_backend`` (env ``WARP_LAB_TENSOR_BACKEND``). The override is a
``ContextVar``, so concurrent requests/threads do not see each other's choice.

Only the three entry points the scorer uses are exposed (``evaluate_point``,
``riemann_tensor_lower``, ``ricci_scalar``); each resolves the engine *per
candidate*, so ``auto`` can mix engines inside one search. JAX is imported
lazily: with ``numeric`` (or ``auto`` without JAX installed) it is never loaded.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import StrEnum
from types import ModuleType

import numpy as np

from warp_lab.config import settings
from warp_lab.metrics.base import MetricCandidate
from warp_lab.tensors import numeric
from warp_lab.tensors.numeric import PointEvaluation


class TensorBackend(StrEnum):
    numeric = "numeric"
    autodiff = "autodiff"
    auto = "auto"


_override: ContextVar[TensorBackend | None] = ContextVar("tensor_backend_override", default=None)


def current_backend() -> TensorBackend:
    return _override.get() or TensorBackend(settings.tensor_backend)


@contextmanager
def use_backend(backend: TensorBackend | str | None) -> Iterator[None]:
    """Temporarily select a backend (``None`` leaves the current choice untouched)."""
    if backend is None:
        yield
        return
    token = _override.set(TensorBackend(backend))
    try:
        yield
    finally:
        _override.reset(token)


def jax_available() -> bool:
    return importlib.util.find_spec("jax") is not None


def _autodiff() -> ModuleType:
    from warp_lab.tensors import autodiff  # imports jax; deliberately lazy

    return autodiff


def engine_for(candidate: MetricCandidate) -> ModuleType:
    """The module (``numeric`` or ``autodiff``) that will evaluate ``candidate``."""
    backend = current_backend()
    if backend is TensorBackend.numeric:
        return numeric
    if backend is TensorBackend.auto and not jax_available():
        return numeric
    if backend is TensorBackend.autodiff and not jax_available():
        raise ImportError('tensor_backend="autodiff" needs JAX: pip install -e ".[jax]"')
    ad = _autodiff()
    if ad.has_jax_metric(candidate):
        return ad
    if backend is TensorBackend.auto:
        return numeric
    raise NotImplementedError(
        f"tensor_backend='autodiff' but no JAX twin for {type(candidate).__name__} "
        f"(supported: {', '.join(ad.supported_types())}); use 'auto' to fall back to finite differences."
    )


def evaluate_point(candidate: MetricCandidate, coords: np.ndarray, h: float | None = None) -> PointEvaluation:
    return engine_for(candidate).evaluate_point(candidate, coords, h)  # type: ignore[no-any-return]


def riemann_tensor_lower(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    return engine_for(candidate).riemann_tensor_lower(candidate, coords, h)  # type: ignore[no-any-return]


def ricci_scalar(candidate: MetricCandidate, coords: np.ndarray, h: float | None = None) -> float:
    return float(engine_for(candidate).ricci_scalar(candidate, coords, h))
