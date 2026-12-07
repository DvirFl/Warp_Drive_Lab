"""D2: evolutionary (mu+lambda) search (search/evolutionary.py + runner score_callback)."""

from __future__ import annotations

import math
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest
from sqlmodel import select

from warp_lab.db.models import Run
from warp_lab.search.evolutionary import (
    INVALID_FITNESS,
    EvolutionConfig,
    Evolver,
    FitnessWeights,
    Individual,
    aggregate_fitness,
    crossover,
    mutate,
    reflect_unit,
    run_evolutionary_search,
    select_survivors,
    tournament,
)
from warp_lab.search.latin_hypercube import Dim, parameter_space
from warp_lab.search.runner import run_candidate_search


def _score(**kw):
    base = {
        "is_valid": True, "effective_ftl_ratio": 0.0, "negative_energy_integral": 0.0,
        "nec_violation_integral": 0.0, "horizon_penalty": 0.0, "tidal_force_inside": 0.0,
        "habitable_volume_score": 1.0,
    }  # fmt: skip
    return SimpleNamespace(**{**base, **kw})


# --- objective -----------------------------------------------------------------------


def test_aggregate_fitness_values_and_direction():
    assert aggregate_fitness(_score()) == 0.0
    assert aggregate_fitness(_score(is_valid=False, effective_ftl_ratio=9.0)) == INVALID_FITNESS
    assert aggregate_fitness(_score(effective_ftl_ratio=math.e - 1)) == pytest.approx(1.0)  # log1p
    base = aggregate_fitness(_score(effective_ftl_ratio=2.0))
    assert aggregate_fitness(_score(effective_ftl_ratio=3.0)) > base
    costs = ("negative_energy_integral", "nec_violation_integral", "horizon_penalty", "tidal_force_inside")
    for cost in costs:
        assert aggregate_fitness(_score(effective_ftl_ratio=2.0, **{cost: 1.0})) < base, cost


def test_weights_are_respected_and_zero_weight_ignores_a_term():
    s = _score(effective_ftl_ratio=2.0, horizon_penalty=3.0, negative_energy_integral=5.0)
    only_ftl = FitnessWeights(negative_energy=0, nec_violation=0, horizon=0, tidal=0)
    assert aggregate_fitness(s, only_ftl) == pytest.approx(math.log1p(2.0))
    harsh = FitnessWeights(horizon=2.0)
    assert aggregate_fitness(s, harsh) < aggregate_fitness(s)
    with_hab = FitnessWeights(habitable=1.0)
    assert aggregate_fitness(s, with_hab) == pytest.approx(aggregate_fitness(s) + 1.0)


def test_non_finite_fitness_is_treated_as_invalid():
    assert aggregate_fitness(_score(horizon_penalty=math.inf)) == INVALID_FITNESS
    assert aggregate_fitness(_score(effective_ftl_ratio=math.nan)) == INVALID_FITNESS


# --- operators -----------------------------------------------------------------------


def test_reflect_unit_folds_into_the_interval():
    x = np.array([-0.3, 0.0, 0.4, 1.0, 1.25, 2.5, -1.7])
    y = reflect_unit(x)
    assert np.all((y >= 0) & (y <= 1))
    np.testing.assert_allclose(y, [0.3, 0.0, 0.4, 1.0, 0.75, 0.5, 0.3], atol=1e-12)


def test_mutate_stays_in_unit_cube_changes_at_least_one_gene_and_is_seeded():
    dims = parameter_space("non_alcubierre_adm").dims  # 30 dims: p(gene) ~ 2/30, forced >= 1
    genes = np.random.default_rng(0).random(len(dims))
    for seed in range(40):
        child = mutate(genes, dims, np.random.default_rng(seed), sigma=0.3)
        assert np.all((child >= 0) & (child < 1.0))
        assert 1 <= int(np.sum(child != genes)) <= 12
    a = mutate(genes, dims, np.random.default_rng(5), 0.1)
    b = mutate(genes, dims, np.random.default_rng(5), 0.1)
    np.testing.assert_array_equal(a, b)


def test_mutate_resamples_categorical_genes_and_steps_continuous_ones():
    dims = (Dim("c", choices=("a", "b", "c")), Dim("x", 0.0, 1.0))
    genes = np.array([0.1, 0.5])
    changed_cat = changed_cont = 0
    for seed in range(200):
        child = mutate(genes, dims, np.random.default_rng(seed), sigma=0.05)
        changed_cat += child[0] != genes[0]
        if child[1] != genes[1]:
            changed_cont += 1
            assert abs(child[1] - 0.5) < 0.3  # a Gaussian *step*, not a resample
    assert changed_cat > 50 and changed_cont > 50  # p(gene) = min(1, 2/d) = 1 here


def test_crossover_takes_every_gene_from_a_parent():
    a, b = np.zeros(50), np.ones(50)
    child = crossover(a, b, np.random.default_rng(1))
    assert set(child) <= {0.0, 1.0} and 10 < child.sum() < 40


def test_tournament_and_truncation_selection():
    pop = [Individual("f", np.zeros(1), fit) for fit in (0.1, 0.9, 0.5, 0.3, 0.7)]
    rng = np.random.default_rng(0)
    assert tournament(pop, 300, rng).fitness == 0.9  # huge tournament -> the best
    assert {tournament(pop, 1, rng).fitness for _ in range(200)} == {0.1, 0.9, 0.5, 0.3, 0.7}
    assert [i.fitness for i in select_survivors(pop, 3)] == [0.9, 0.7, 0.5]
    tied = [Individual("f", np.zeros(1), 1.0), Individual("g", np.zeros(1), 1.0)]
    assert select_survivors(tied, 1)[0].family == "f"  # stable: earlier wins


def test_config_validation():
    for bad in ({"mu": 0}, {"lam": 0}, {"tournament": 0}, {"mutation_sigma": 0.0}, {"crossover_prob": 1.5}):
        with pytest.raises(ValueError):
            EvolutionConfig(**bad)
    assert EvolutionConfig(mu=5).offspring == 5 and EvolutionConfig(mu=5, lam=9).offspring == 9


# --- the engine (synthetic objective: no physics) -----------------------------------------

TARGET = np.array([0.7, 0.3, 0.55])


def _unit_of(cand):
    p = cand.params
    return np.array([(p["v_s"] - 1.2) / 3.8, (p["radius"] - 0.5) / 2.5, (p["sigma"] - 4) / 11])


def _peak(cand) -> float:
    return -float(np.sum((_unit_of(cand) - TARGET) ** 2))


def _evolve(seed, n, **cfg):
    ev = Evolver(("alcubierre_benchmark",), np.random.default_rng(seed), EvolutionConfig(**cfg))
    for _, cand in islice(ev.stream(), n):
        ev.tell(_peak(cand))
    return ev


def test_evolution_beats_random_search_at_equal_budget_on_a_synthetic_peak():
    """Measured (n=120, 10 seeds): evolved squared error 1.0e-3 vs random 2.5e-2, better on 10/10."""
    space = parameter_space("alcubierre_benchmark")
    evolved, random_ = [], []
    for seed in range(10):
        evolved.append(-_evolve(seed, 120, mu=8).best_fitness)
        rng = np.random.default_rng(seed)
        random_.append(-max(_peak(space.build(space.decode(rng.random(3)))) for _ in range(120)))
    assert np.mean(evolved) < 0.2 * np.mean(random_)
    assert sum(e < r for e, r in zip(evolved, random_, strict=True)) >= 9


def test_best_so_far_never_decreases_and_has_one_entry_per_evaluation():
    ev = _evolve(3, 70, mu=6, lam=4)
    h = ev.best_history
    assert len(h) == 70 == ev.evaluations
    assert all(b >= a for a, b in zip(h, h[1:], strict=False))
    assert h[-1] > h[5]  # it actually improves after the initial population
    assert ev.generation >= 1 and len(ev.population) == 6


def test_population_keeps_the_elite_across_generations():
    ev = _evolve(1, 60, mu=5)
    assert ev.best_fitness == max(i.fitness for i in ev.population)  # (mu+lambda): elite survives


def test_initial_population_is_round_robin_over_families_and_stratified():
    fams = ("alcubierre_benchmark", "dynamic_pulse")
    ev = Evolver(fams, np.random.default_rng(0), EvolutionConfig(mu=6))
    first = [fam for fam, _ in islice(ev.stream(), 6)]
    assert first == [fams[i % 2] for i in range(6)]


def test_offspring_stay_within_their_parents_family():
    fams = ("alcubierre_benchmark", "dynamic_pulse", "matter_first")
    ev = Evolver(fams, np.random.default_rng(2), EvolutionConfig(mu=6, lam=6))
    seen = []
    for fam, cand in islice(ev.stream(), 30):
        assert cand.family == fam
        seen.append(fam)
        ev.tell(float(len(seen) % 7))
    assert set(seen) == set(fams)


def test_tell_before_ask_and_bad_families_fail_cleanly():
    ev = Evolver(("alcubierre_benchmark",), np.random.default_rng(0), EvolutionConfig())
    with pytest.raises(RuntimeError, match="before any candidate"):
        ev.tell(0.0)
    with pytest.raises(ValueError, match="no free parameters"):
        Evolver(("minkowski",), np.random.default_rng(0), EvolutionConfig())
    with pytest.raises(ValueError, match="duplicates"):
        Evolver(("dynamic_pulse", "dynamic_pulse"), np.random.default_rng(0), EvolutionConfig())


def test_deterministic_given_seed():
    a = [c.params for _, c in islice(_replay(4), 20)]
    b = [c.params for _, c in islice(_replay(4), 20)]
    assert a == b


def _replay(seed):
    ev = Evolver(("alcubierre_benchmark",), np.random.default_rng(seed), EvolutionConfig(mu=4))
    for i, item in enumerate(ev.stream()):
        yield item
        ev.tell(float(i % 5))


# --- integration with the runner / DB --------------------------------------------------------


def test_run_evolutionary_search_end_to_end(session, small_grid):
    fams = ("alcubierre_benchmark", "dynamic_pulse")
    cfg = EvolutionConfig(mu=4)
    summary = run_evolutionary_search(session, n=12, families=fams, config=cfg, grid=small_grid, seed=1)
    assert summary.n_generated == 12 and 0 < summary.n_saved <= 12
    h = summary.best_fitness_history
    assert len(h) == 12 and all(b >= a for a, b in zip(h, h[1:], strict=False))
    run = session.get(Run, summary.run_id)
    assert run.search_mode == "evolutionary+novelty" and run.status == "completed"
    assert run.config["mu"] == 4 and run.config["lam"] == 4 and run.config["weights"]["ftl"] == 1.0


def test_run_evolutionary_search_fails_fast_without_creating_a_run(session, small_grid):
    with pytest.raises(ValueError, match="no free parameters"):
        run_evolutionary_search(session, n=5, families=("minkowski",), grid=small_grid)
    assert session.exec(select(Run)).all() == []


def test_score_callback_fires_for_every_candidate_including_invalid_ones(session, small_grid):
    from warp_lab.metrics.alcubierre import AlcubierreCandidate

    seen = []
    alc = AlcubierreCandidate({"v_s": 2.0, "radius": 1.0, "sigma": 8.0})
    cands = iter([("alcubierre_benchmark", alc)] * 3)
    summary = run_candidate_search(
        session, cands, 3, search_mode="t", config={}, run_name="t", grid=small_grid,
        score_callback=lambda fam, cand, score: seen.append((fam, score.is_valid)),
    )  # fmt: skip
    assert len(seen) == 3 == summary.n_generated


# --- RestartEvolver / EvolutionConfig.restarts ------------------------------------------------------------

import hashlib  # noqa: E402
import json  # noqa: E402

from warp_lab.metrics.base import FAMILIES  # noqa: E402
from warp_lab.search.evolutionary import RestartEvolver  # noqa: E402
from warp_lab.search.latin_hypercube import supported_families  # noqa: E402


def _drive(evolver, take):
    """Consume ``take`` candidates, telling a deterministic synthetic fitness after each."""
    items = []
    for i, (fam, cand) in enumerate(islice(evolver.stream(), take)):
        items.append([fam, cand.params])
        evolver.tell(float(i % 7) / 10)
    return items


def _digest(items):
    return hashlib.md5(json.dumps(items, sort_keys=True, default=float).encode()).hexdigest()


@pytest.mark.parametrize(
    ("seed", "k", "n_total", "expected"),
    [
        (200, 2, 40, "1ffecc88dd6ce9f6ff702d13f58dbd94"),
        (203, 4, 48, "98b5a230efaa904ff8b1643a21da4085"),
    ],
)
def test_promoted_restart_evolver_reproduces_committed_result_streams(seed, k, n_total, expected):
    """The fingerprints were taken from the experiment script's original local class *before* it was
    promoted into the library, so arms D/E (experiments/results) remain reproducible byte for byte."""
    fams = supported_families(FAMILIES)
    ev = RestartEvolver(fams, seed, EvolutionConfig(mu=8), k, n_total)
    assert _digest(_drive(ev, n_total)) == expected


def test_restarts_are_independent_runs_with_their_own_budget():
    ev = RestartEvolver(("alcubierre_benchmark", "dynamic_pulse"), 5, EvolutionConfig(mu=3), 2, 6)
    items = _drive(ev, 6)
    assert [sub.evaluations for sub in ev.subs] == [3, 3] and ev.evaluations == 6
    assert items[0][1] != items[3][1]  # the 2nd restart starts from a fresh design, not a continuation
    again = RestartEvolver(("alcubierre_benchmark", "dynamic_pulse"), 5, EvolutionConfig(mu=3), 2, 6)
    assert _drive(again, 6) == items  # deterministic per seed


def test_restart_budget_split_gives_the_remainder_to_the_last_restart():
    ev = RestartEvolver(("alcubierre_benchmark",), 1, EvolutionConfig(mu=2), 3, 10)
    assert ev.budgets == [3, 3, 4] and sum(ev.budgets) == 10
    assert len(_drive(ev, 10)) == 10
    assert [sub.evaluations for sub in ev.subs] == [3, 3, 4]


def test_restart_best_history_spans_all_restarts_and_never_decreases():
    ev = RestartEvolver(("alcubierre_benchmark", "dynamic_pulse"), 2, EvolutionConfig(mu=3), 2, 8)
    _drive(ev, 8)
    h = ev.best_history
    assert len(h) == 8 and all(b >= a for a, b in zip(h, h[1:], strict=False))


def test_restart_evolver_rejects_impossible_requests():
    with pytest.raises(ValueError, match="cannot be split"):
        RestartEvolver(("alcubierre_benchmark",), 1, EvolutionConfig(), 5, 3)
    with pytest.raises(ValueError, match="restarts"):
        RestartEvolver(("alcubierre_benchmark",), 1, EvolutionConfig(), 0, 10)
    with pytest.raises(ValueError, match="restarts"):
        EvolutionConfig(restarts=0)
    with pytest.raises(RuntimeError, match="before any candidate"):
        RestartEvolver(("alcubierre_benchmark",), 1, EvolutionConfig(), 2, 4).tell(0.0)
    with pytest.raises(ValueError, match="no free parameters"):
        RestartEvolver(("minkowski",), 1, EvolutionConfig(), 2, 4).stream().__next__()


def test_run_evolutionary_search_with_restarts_end_to_end(session, small_grid):
    cfg = EvolutionConfig(mu=3, restarts=2)
    fams = ("alcubierre_benchmark", "dynamic_pulse")
    summary = run_evolutionary_search(session, n=10, families=fams, config=cfg, grid=small_grid, seed=1)
    assert summary.n_generated == 10 and len(summary.best_fitness_history) == 10
    run = session.get(Run, summary.run_id)
    assert run.config["restarts"] == 2 and run.search_mode == "evolutionary+novelty"


def test_single_run_behavior_is_unchanged_by_the_restarts_option(session, small_grid):
    """restarts=1 must take the original code path: the stored candidates are exactly what a plain Evolver
    produces when driven by the same real scores."""
    from warp_lab.db.models import Candidate
    from warp_lab.physics.scoring import score_candidate

    fams = ("alcubierre_benchmark", "dynamic_pulse")
    summary = run_evolutionary_search(
        session, n=8, families=fams, config=EvolutionConfig(mu=3), grid=small_grid, seed=9, save_invalid=True
    )
    stored = [
        c.params
        for c in session.exec(
            select(Candidate).where(Candidate.run_id == summary.run_id).order_by(Candidate.id)
        ).all()
    ]
    plain = Evolver(fams, np.random.default_rng(9), EvolutionConfig(mu=3))
    expected = []
    for _fam, cand in islice(plain.stream(), 8):
        plain.tell(aggregate_fitness(score_candidate(cand, grid=small_grid)))
        expected.append(json.loads(json.dumps(cand.params, default=float)))
    assert stored == expected


# --- sparse evolution --------------------------------------------------------------------------------------


def test_sparse_evolver_uses_spaces_with_presence_genes_and_can_flip_them():
    fams = ("proper_distance_shortcut",)
    ev = Evolver(fams, np.random.default_rng(3), EvolutionConfig(mu=4, sparse=True))
    dims = ev.spaces["proper_distance_shortcut"].dims
    flags = [d.name for d in dims if d.name.endswith("_on")]
    assert flags == ["shift_x_on", "shift_y_on", "shift_z_on", "lapse_on"]
    items = []
    for i, (_f, cand) in enumerate(islice(ev.stream(), 40)):
        items.append(cand)
        ev.tell(float(i % 5))
    empties = [c for c in items if not any(c.params["shift_bumps"][a] for a in "xyz")]
    assert any(c.params["shift_bumps"]["x"] for c in items) and empties  # both present and absent bumps occur
    assert ev.cfg.sparse is True


def test_default_evolver_is_not_sparse_and_run_config_records_the_flag(session, small_grid):
    assert EvolutionConfig().sparse is False
    cfg = EvolutionConfig(mu=3, sparse=True)
    fams = ("proper_distance_shortcut",)
    s = run_evolutionary_search(session, n=6, families=fams, config=cfg, grid=small_grid, seed=1)
    assert session.get(Run, s.run_id).config["sparse"] is True
