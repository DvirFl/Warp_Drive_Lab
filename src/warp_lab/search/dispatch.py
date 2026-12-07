"""One entry point for "run a search in mode X", shared by the CLI, API and UI.

Without this, each front end grew its own copy of the random/LHS/evolutionary
``if/elif`` plus its own wording of the same caveats. Everything mode-specific
that a front end needs lives here: the mode enum, which families a mode
supports, the stored ``search_mode`` label, the evolve+uniform-grid warning
text, and :func:`run_search`.

The search functions are imported *inside* :func:`run_search` on purpose: tests
(and the API's failure-recovery regression test) monkeypatch
``warp_lab.search.<module>.run_*_search``, which only takes effect if the call
site resolves the attribute at call time (see the handoff's note on local imports).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum

from sqlmodel import Session

from warp_lab.metrics.sampling import GridLike, GridMode
from warp_lab.search.runner import RunSummary
from warp_lab.tensors.backend import TensorBackend, use_backend


class SearchMode(StrEnum):
    random = "random"  # mode 1 (+ novelty ranking)
    lhs = "lhs"  # mode 2: Latin hypercube
    evolve = "evolve"  # mode 3: (mu+lambda) evolutionary search
    nsga2 = "nsga2"  # mode 4: NSGA-II multi-objective search (FTL ratio up, energy down, NEC violation down)


DEFAULT_POPULATION = 8

_LABELS = {
    SearchMode.random: "random_valid",
    SearchMode.lhs: "latin_hypercube",
    SearchMode.evolve: "evolutionary",
    SearchMode.nsga2: "nsga2",
}

EVOLVE_UNIFORM_GRID_WARNING = (
    "evolve + uniform grid: a coarse grid can miss thin walls, and the search will breed "
    "candidates that hide their exotic energy there. Use the importance grid mode instead."
)


IMPORTANCE_WEIGHTED_WARNING = (
    "importance_weighted is EXPERIMENTAL (promoted only for --sampler lhs --sparse): feature draws are "
    "shared by estimated strength and bump "
    "proposals are truncated to the box. It cut the cheap grid's fitness error (60 fresh candidates). "
    "In sparse-LHS search it raised held-out fitness by +0.016 (32 fresh seeds, CI +0.006..+0.029) with no "
    "run more than 0.013 worse; in random search the gain was not significant on its own (+0.030, then "
    "+0.017) and one run got 0.099 worse. No evidence for evolve (experiments/README.md, findings 11-13)."
)


def search_mode_label(mode: SearchMode, use_novelty: bool = True) -> str:
    """The ``Run.search_mode`` string the search functions store (``..+novelty`` suffix)."""
    return _LABELS[mode] + ("+novelty" if use_novelty else "")


PROMOTED_GRID_NOTE = (
    "importance_weighted is the default grid for sparse LHS: promoted on the project owner's instruction "
    "(experiments/README.md finding 13: held-out fitness +0.016, 95% CI +0.006..+0.029, over 32 fresh seeds; "
    "pooled with finding 12, 48 pairs, +0.019, CI +0.009..+0.031; no run more than 0.013 worse). The "
    "pre-registered bar (+0.02) was not met, so this is a judgement, not a threshold result; it is not "
    "evidence for random search or evolve, where the variant stays EXPERIMENTAL. "
    "Pass --grid-mode to override."
)


def promoted_grid_mode(mode: SearchMode, sparse: bool) -> GridMode | None:
    """The grid mode that is the default for this combination, or ``None`` (the plain default applies)."""
    return GridMode.importance_weighted if mode is SearchMode.lhs and sparse else None


def resolve_grid_mode(mode: SearchMode, sparse: bool, requested: GridMode | None) -> GridMode:
    """An explicit request wins; else the promoted mode for sparse LHS; else ``uniform`` (the old default)."""
    return requested or promoted_grid_mode(mode, sparse) or GridMode.uniform


def grid_warning(mode: SearchMode, grid_mode: GridMode, sparse: bool = False) -> str | None:
    """Caveat to show when the combination is known to mislead, else ``None``."""
    if mode in (SearchMode.evolve, SearchMode.nsga2) and grid_mode is GridMode.uniform:
        return EVOLVE_UNIFORM_GRID_WARNING
    if grid_mode is GridMode.importance_weighted and promoted_grid_mode(mode, sparse) is not grid_mode:
        return IMPORTANCE_WEIGHTED_WARNING
    return None


def grid_note(mode: SearchMode, grid_mode: GridMode, sparse: bool = False) -> str | None:
    """Evidence note for the promoted combination (sparse LHS on ``importance_weighted``), else ``None``."""
    if grid_mode is GridMode.importance_weighted and promoted_grid_mode(mode, sparse) is grid_mode:
        return PROMOTED_GRID_NOTE
    return None


# Per the committed experiment (experiments/README.md) the plateau needed ~120-190 evaluations per run.
SHORT_RESTART_EVALUATIONS = 150


def restart_error(
    mode: SearchMode, n: int, restarts: int, population: int = DEFAULT_POPULATION
) -> str | None:
    """Why ``restarts`` cannot be honored for this request (else ``None``)."""
    if restarts < 1:
        return "restarts must be >= 1"
    if restarts == 1:
        return None
    if mode is not SearchMode.evolve:
        return f"restarts apply only to the evolve search mode (got {mode.value!r})"
    if n < restarts:
        return f"n={n} cannot be split into {restarts} restarts"
    if n // restarts < population:
        return (
            f"each of {restarts} restarts gets only {n // restarts} evaluations, fewer than the "
            f"population size {population}; lower restarts or raise n"
        )
    return None


def restart_warning(mode: SearchMode, n: int, restarts: int) -> str | None:
    """Caveat for restarts that are probably too short to converge (``None`` otherwise)."""
    if mode is SearchMode.evolve and restarts > 1 and n // restarts < SHORT_RESTART_EVALUATIONS:
        return (
            f"{restarts} restarts of ~{n // restarts} evaluations each: in the committed experiment "
            "(experiments/README.md) good runs needed ~120-190 evaluations, so short restarts rarely "
            "reach the best region. Prefer fewer, longer restarts."
        )
    return None


SPARSE_NOTE = (
    "sparse LHS: bumps may be absent (a presence gene per shift axis and for the lapse list). In the "
    "committed experiments (experiments/README.md, findings 8-9) it has the same average as random search "
    "but half its spread and a much safer worst run; it cannot represent more than one bump per list."
)


def sparse_error(mode: SearchMode, sparse: bool) -> str | None:
    """Why ``sparse`` cannot be honored (else ``None``). Only Latin hypercube is supported: sparse *evolve*
    exists in the library but did not beat random search (finding 8), so it is not offered here."""
    if sparse and mode is not SearchMode.lhs:
        return f"sparse applies only to the lhs search mode (got {mode.value!r})"
    return None


def sparse_note(mode: SearchMode, sparse: bool) -> str | None:
    """What a sparse request buys (and costs), to show alongside it; ``None`` when not applicable."""
    return SPARSE_NOTE if sparse and mode is SearchMode.lhs else None


def backend_error(backend: TensorBackend | str | None, families: Sequence[str]) -> str | None:
    """Why a *strict* ``autodiff`` request cannot run these families (else ``None``).

    ``numeric`` and ``auto`` always work (``auto`` falls back per candidate), so only
    ``autodiff`` is checked: JAX must be installed and every family needs a JAX twin.
    Checked up front so a bad request fails fast instead of mid-run.
    """
    if backend is None or TensorBackend(backend) is not TensorBackend.autodiff:
        return None
    from warp_lab.tensors.backend import jax_available

    if not jax_available():
        return 'tensor backend "autodiff" needs JAX: pip install -e ".[jax]"'
    import numpy as np

    from warp_lab.metrics.generators import sample_candidate
    from warp_lab.tensors.autodiff import has_jax_metric

    rng = np.random.default_rng(0)
    missing = [f for f in families if not has_jax_metric(sample_candidate(f, rng))]
    if missing:
        return f'tensor backend "autodiff" has no JAX twin for families {missing}; use "auto" to fall back'
    return None


def resolve_families(
    mode: SearchMode, families: Sequence[str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split ``families`` into ``(usable, skipped)`` for ``mode``.

    Random search takes every family; LHS/evolve need a fixed parameter space, so
    families without one (``minkowski``) are returned as skipped. Callers decide
    whether skipping is a note (CLI/UI) or an error (API with an explicit list).
    """
    if mode is SearchMode.random:
        return tuple(families), ()
    from warp_lab.search.latin_hypercube import supported_families

    usable = supported_families(tuple(families))
    return usable, tuple(f for f in families if f not in usable)


def run_search(
    session: Session,
    mode: SearchMode,
    n: int,
    families: tuple[str, ...],
    *,
    grid: GridLike | None = None,
    seed: int | None = None,
    run_name: str = "search",
    save_invalid: bool = False,
    population: int = DEFAULT_POPULATION,
    progress_callback: Callable[[int, int, str], None] | None = None,
    run_id: int | None = None,
    backend: TensorBackend | str | None = None,
    restarts: int = 1,
    sparse: bool = False,
) -> RunSummary:
    """Run ``n`` evaluations in ``mode``; same scoring, novelty ranking and storage for all modes.

    ``backend`` selects the tensor engine for the whole search (``None`` = ambient setting).
    ``sparse`` (lhs only; see :func:`sparse_error`) lets bumps be absent."""
    with use_backend(backend):
        return _dispatch(session, mode, n, families, grid, seed, run_name, save_invalid,
                         population, progress_callback, run_id, restarts, sparse)  # fmt: skip


def _dispatch(
    session: Session,
    mode: SearchMode,
    n: int,
    families: tuple[str, ...],
    grid: GridLike | None,
    seed: int | None,
    run_name: str,
    save_invalid: bool,
    population: int,
    progress_callback: Callable[[int, int, str], None] | None,
    run_id: int | None,
    restarts: int,
    sparse: bool = False,
) -> RunSummary:
    if (problem := restart_error(mode, n, restarts, population)) is not None:
        raise ValueError(problem)
    if (problem := sparse_error(mode, sparse)) is not None:
        raise ValueError(problem)
    common = dict(
        n=n,
        families=families,
        run_name=run_name,
        grid=grid,
        seed=seed,
        save_invalid=save_invalid,
        progress_callback=progress_callback,
        run_id=run_id,
    )
    if mode is SearchMode.evolve:
        from warp_lab.search.evolutionary import EvolutionConfig, run_evolutionary_search

        cfg = EvolutionConfig(mu=population, restarts=restarts)
        return run_evolutionary_search(session, config=cfg, **common)  # type: ignore[arg-type]
    if mode is SearchMode.nsga2:
        from warp_lab.search.evolutionary import EvolutionConfig
        from warp_lab.search.nsga2 import run_nsga2_search

        return run_nsga2_search(session, config=EvolutionConfig(mu=population), **common)  # type: ignore[arg-type]
    if mode is SearchMode.lhs:
        from warp_lab.search.latin_hypercube import run_lhs_search

        return run_lhs_search(session, sparse=sparse, **common)  # type: ignore[arg-type]
    from warp_lab.search.random_valid import run_random_search

    return run_random_search(session, **common)  # type: ignore[arg-type]
