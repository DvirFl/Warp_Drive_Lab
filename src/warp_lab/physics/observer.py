"""Which energy density the *fitness* uses: the legacy "static" observer or the Eulerian one (P0 item 3).

``energy_density_static`` (the historical fitness term) uses the eigenvector of the coordinate-basis
metric matrix as its observer: not tensorial, and not the Eulerian (slice-normal) observer that
``energy_density_eulerian`` uses and that ``energy_scale`` quotes (finding 18: they rank weak-shift
candidates alike, Spearman 0.989, but the static one under-counts ``dynamic_pulse`` by ~43% and
over-counts the Alcubierre benchmark by 1.48x).

``observer="static"`` (default) changes nothing. ``observer="eulerian"`` makes ``score_candidate`` build
``total_abs_energy`` and ``negative_energy_integral`` (the energy term of ``aggregate_fitness``) from the
Eulerian density; points where the Eulerian observer is undefined (``nan``) contribute 0, as in
``eulerian_negative_energy_integral``. The NEC term is observer-independent and the WEC/DEC terms keep their
own observer sets. Choose per call (``score_candidate(observer=...)``), for a block of code
(``use_observer``), or process-wide (``WARP_LAB_ENERGY_OBSERVER``). Searches record a non-default choice in
their run config and ``rescore`` replays it; stored score rows carry no marker, so do not mix the two in one
table without that config.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from warp_lab.config import settings

OBSERVERS = ("static", "eulerian")

_override: ContextVar[str | None] = ContextVar("energy_observer_override", default=None)


def validate_observer(name: str) -> str:
    if name not in OBSERVERS:
        raise ValueError(f"unknown energy observer {name!r}; choose one of {', '.join(OBSERVERS)}")
    return name


def current_observer() -> str:
    """The observer in force: an enclosing ``use_observer``, else ``settings.energy_observer``."""
    return validate_observer(_override.get() or settings.energy_observer)


@contextmanager
def use_observer(observer: str | None) -> Iterator[None]:
    """Make ``observer`` the ambient choice inside the block (``None``: keep the current one)."""
    if observer is None:
        yield
        return
    token = _override.set(validate_observer(observer))
    try:
        yield
    finally:
        _override.reset(token)
