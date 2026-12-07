"""Which FTL term the *fitness* uses: the declared velocity (legacy) or the measured time advance.

``ftl_measure="declared"`` (default) is the historical term (finding 18: it is the candidate's declared
characteristic velocity). ``"navigation"`` is the geometry-derived ratio of ``physics.navigation``
(finding 19), so ``effective_ftl_ratio`` and therefore ``aggregate_fitness`` reward a measured time
advantage. Like the energy observer (``physics/observer.py``) it can be chosen per call
(``score_candidate(ftl_measure=...)``), for a block of code (:func:`use_ftl_measure`) or process-wide
(``WARP_LAB_FTL_MEASURE``).

``cache=True`` memoises navigation results in this process, keyed by (family, parameters, endpoints, lattice
config): the measure depends on none of the grid, the observer or the weights, so one solve serves every
scoring of the same candidate (selection grid, held-out grid, both observers). Searches record a non-default
choice in their run config and ``rescore`` replays it; stored score rows carry no marker.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass

import numpy as np

from warp_lab.config import settings
from warp_lab.physics.navigation import NavigationConfig, NavigationResult

FTL_MEASURES = ("declared", "navigation")
_CACHE_LIMIT = 200_000


@dataclass(frozen=True)
class FTLOptions:
    measure: str = "declared"
    navigation: NavigationConfig | None = None
    cache: bool = False


_override: ContextVar[FTLOptions | None] = ContextVar("ftl_options_override", default=None)
_memo: dict[str, NavigationResult] = {}


def validate_ftl_measure(name: str) -> str:
    if name not in FTL_MEASURES:
        raise ValueError(f"unknown FTL measure {name!r}; choose one of {', '.join(FTL_MEASURES)}")
    return name


def current_ftl_options() -> FTLOptions:
    """The options in force: an enclosing ``use_ftl_measure``, else ``settings.ftl_measure`` with defaults."""
    opts = _override.get()
    return opts if opts is not None else FTLOptions(validate_ftl_measure(settings.ftl_measure))


@contextmanager
def use_ftl_measure(
    measure: str | None, navigation: NavigationConfig | None = None, cache: bool = False
) -> Iterator[None]:
    """Make ``measure`` the ambient FTL term inside the block (``None``: keep the current options)."""
    if measure is None:
        yield
        return
    token = _override.set(FTLOptions(validate_ftl_measure(measure), navigation, cache))
    try:
        yield
    finally:
        _override.reset(token)


def options_record() -> dict:
    """Run-config entry for a non-default choice (``{}`` for the legacy declared term)."""
    o = current_ftl_options()
    if o.measure == "declared":
        return {}
    return {"ftl_measure": o.measure, "ftl_navigation": asdict(o.navigation) if o.navigation else None}


def options_from_config(config: dict | None) -> FTLOptions | None:
    """Rebuild the options a run was scored with (``None``: the default declared term)."""
    cfg = config or {}
    if cfg.get("ftl_measure", "declared") == "declared":
        return None
    nav = cfg.get("ftl_navigation")
    config_obj = NavigationConfig(**nav) if nav else None
    return FTLOptions(validate_ftl_measure(cfg["ftl_measure"]), config_obj, True)


def _key(candidate, a: np.ndarray, b: np.ndarray, nav: NavigationConfig | None) -> str | None:
    try:
        params = json.dumps(candidate.params, sort_keys=True, default=lambda o: np.asarray(o).tolist())
    except (TypeError, ValueError):
        return None
    cfg = json.dumps(asdict(nav), sort_keys=True) if nav else "default"
    return f"{candidate.family}|{params}|{np.asarray(a).tolist()}|{np.asarray(b).tolist()}|{cfg}"


def cached_arrival(
    compute, candidate, a: np.ndarray, b: np.ndarray, nav: NavigationConfig | None
) -> NavigationResult:
    """``compute()`` the navigation result, memoised when the ambient options ask for it."""
    if not current_ftl_options().cache:
        return compute()
    key = _key(candidate, a, b, nav)
    if key is None:
        return compute()
    hit = _memo.get(key)
    if hit is None:
        if len(_memo) >= _CACHE_LIMIT:
            _memo.clear()
        hit = _memo[key] = compute()
    return hit


def clear_cache() -> None:
    _memo.clear()
