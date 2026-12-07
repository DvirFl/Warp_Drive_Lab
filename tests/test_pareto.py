"""P0 item 4: non-dominated sorting, the NSGA-II evolver and mode, `warp-lab pareto`, and the UI page."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from warp_lab.cli import app
from warp_lab.db.models import Run
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.ftl_options import use_ftl_measure
from warp_lab.physics.navigation import NavigationConfig
from warp_lab.search.dispatch import SearchMode, grid_warning, run_search
from warp_lab.search.evolutionary import EvolutionConfig
from warp_lab.search.nsga2 import (
    MAXIMIZE,
    MOIndividual,
    NSGA2Evolver,
    assign_ranks,
    crowded_better,
    crowded_tournament,
    objective_vector,
    run_nsga2_search,
    select_survivors_nsga2,
)
from warp_lab.search.pareto import crowding_distance, non_dominated_sort, pareto_front, pareto_ranks

runner = CliRunner()
GRID = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=0)
CHEAP = NavigationConfig(spacing=0.5, pad=2.0, half_width=2.0)
UI_DIR = Path(__file__).resolve().parents[1] / "src" / "warp_lab" / "ui"


@pytest.fixture(scope="module", autouse=True)
def isolated_db(tmp_path_factory):
    import warp_lab.db.session as db_session_module

    original_engine = db_session_module.engine
    tmp = tmp_path_factory.mktemp("pareto_db")
    db_session_module.engine = db_session_module.create_engine(
        f"sqlite:///{tmp}/test.db", connect_args={"check_same_thread": False}
    )
    db_session_module.init_db()
    yield
    db_session_module.engine = original_engine
    import streamlit as st

    st.cache_resource.clear()  # ensure_db() is cached: a stale entry would stop test_ui initialising its DB


# --- non-dominated sorting and crowding -----------------------------------------------------------------


def test_fronts_peel_in_order_and_front_zero_is_pareto_front():
    pts = [(3, 1), (2, 2), (1, 3), (2, 1), (1, 1), (0, 0)]  # maximise both
    fronts = non_dominated_sort(pts, (True, True))
    assert sorted(fronts[0]) == [0, 1, 2] and [sorted(f) for f in fronts][1:] == [[3], [4], [5]]
    assert sorted(fronts[0]) == sorted(pareto_front(pts, (True, True)))
    assert sum(len(f) for f in fronts) == len(pts)
    # minimisation flips the order
    assert non_dominated_sort(pts, (False, False))[0] == [5]


def test_nan_rows_are_unranked_and_ties_share_a_front():
    pts = [(1.0, 1.0), (math.nan, 0.0), (1.0, 1.0), (0.0, 0.0)]
    fronts = non_dominated_sort(pts, (True, True))
    assert sorted(fronts[0]) == [0, 2] and 1 not in sum(fronts, [])
    assert pareto_ranks(pts, (True, True))[1] == (-1, 0.0)


def test_crowding_distance_boundaries_interior_and_degenerate_front():
    pts = [(0.0, 3.0), (1.0, 2.0), (2.0, 1.0), (3.0, 0.0)]
    cd = crowding_distance(pts, [0, 1, 2, 3], (True, True))
    assert (
        cd[0] == cd[3] == math.inf and cd[1] == pytest.approx(cd[2]) and cd[1] == pytest.approx(4 / 3)
    )  # 2/3 of the range per objective, two objectives
    assert crowding_distance(pts, [0, 1], (True, True)) == {0: math.inf, 1: math.inf}
    same = [(1.0, 1.0)] * 4  # zero range adds nothing
    assert crowding_distance(same, [0, 1, 2, 3], (True, True))[1] == 0.0
    # a point between two close neighbours is more crowded than one with distant neighbours
    pts2 = [(0.0, 10.0), (1.0, 9.0), (1.1, 8.9), (5.0, 5.0), (10.0, 0.0)]
    cd2 = crowding_distance(pts2, [0, 1, 2, 3, 4], (True, True))
    assert cd2[1] < cd2[3]


# --- NSGA-II selection -----------------------------------------------------------------------------------


def _ind(obj, rank=0, crowd=0.0):
    return MOIndividual(
        "modified_gravity_sandbox", np.zeros(2), objectives=tuple(obj), rank=rank, crowd=crowd
    )


def test_survivors_fill_fronts_then_truncate_by_crowding_keeping_extremes():
    # objectives: (ftl up, energy down, nec down); a front of 5 trade-offs plus a dominated point
    front = [_ind((i, i, 0.0)) for i in range(5)]
    dominated = _ind((0.0, 9.0, 1.0))
    pool = [dominated, *front]

    def has(group, member):  # identity: dataclass equality would compare the numpy genes
        return any(g is member for g in group)

    survivors = select_survivors_nsga2(pool, 3)
    assert len(survivors) == 3 and not has(survivors, dominated)
    assert has(survivors, front[0]) and has(
        survivors, front[4]
    )  # boundary points (infinite crowding) survive
    everyone = select_survivors_nsga2(pool, 6)
    assert len(everyone) == 6 and has(everyone, dominated)


def test_crowded_comparison_and_tournament_prefer_better_fronts():
    a, b, c = (
        _ind((1, 0, 0), rank=0, crowd=1.0),
        _ind((1, 0, 0), rank=1, crowd=9.0),
        _ind((1, 0, 0), rank=0, crowd=2.0),
    )
    assert crowded_better(a, b) and not crowded_better(b, a) and crowded_better(c, a)
    rng = np.random.default_rng(0)
    picks = {id(crowded_tournament([a, b, c], 3, rng)) for _ in range(40)}
    assert (
        id(b) not in picks and id(c) in picks
    )  # a size-3 tournament over 3 never returns the worst-front one


def test_objective_vector_orients_and_penalises_invalid(session):
    from warp_lab.metrics.alcubierre import AlcubierreCandidate
    from warp_lab.physics.scoring import score_candidate

    s = score_candidate(AlcubierreCandidate(), grid=GRID, backend="numeric")
    v = objective_vector(s)
    assert v[0] == s.effective_ftl_ratio and v[1] == s.eulerian_negative_energy_integral and v[1] > 0
    assert MAXIMIZE == (True, False, False)
    invalid = score_candidate(AlcubierreCandidate({"radius": -1.0}), grid=GRID, backend="numeric")
    if not invalid.is_valid:
        assert objective_vector(invalid) == (-math.inf, math.inf, math.inf)


def test_evolver_keeps_a_diverse_population_on_a_pure_trade_off():
    cfg = EvolutionConfig(mu=6, lam=6)
    evolver = NSGA2Evolver(("modified_gravity_sandbox",), np.random.default_rng(3), cfg)
    stream = evolver.stream()
    with pytest.raises(RuntimeError):
        evolver.tell_objectives((0, 0, 0))  # nothing asked for yet
    for _ in range(36):
        next(stream)
        x = float(evolver._pending.genes[0])  # type: ignore[union-attr]
        evolver.tell_objectives(
            (x, x, 0.0)
        )  # more FTL costs proportionally more energy: every point is non-dominated
    assert len(evolver.population) <= cfg.mu and evolver.generation >= 3
    assign_ranks(evolver.population)
    assert all(p.rank == 0 for p in evolver.population)
    xs = sorted(float(p.genes[0]) for p in evolver.population)
    assert xs[-1] - xs[0] > 0.3  # crowding kept the spread instead of collapsing to one point
    assert evolver.front_history[-1] >= 6 and len(evolver.front_history) == 36
    with pytest.raises(NotImplementedError):
        evolver.tell(1.0)


# --- the search mode, the CLI command, the UI ---------------------------------------------------------------


def test_nsga2_search_mode_runs_and_records_its_objectives():
    from warp_lab.db.session import get_session

    with get_session() as session:
        summary = run_search(
            session, SearchMode.nsga2, 12, ("modified_gravity_sandbox", "non_alcubierre_adm"),
            grid=GRID, seed=5, population=4,
        )  # fmt: skip
        run = session.get(Run, summary.run_id)
        assert run is not None and run.search_mode == "nsga2+novelty"
        assert run.config["objectives"] == [
            "ftl_ratio",
            "eulerian_negative_energy_integral",
            "nec_violation_integral",
        ]
        assert run.config["maximize"] == [True, False, False] and summary.n_generated == 12
        assert len(summary.best_fitness_history) == 12
    from warp_lab.metrics.sampling import GridMode

    assert (
        grid_warning(SearchMode.nsga2, GridMode.uniform) is not None
    )  # a coarse uniform grid misleads it like evolve
    assert grid_warning(SearchMode.nsga2, GridMode.importance) is None
    assert callable(run_nsga2_search)


def _make_run(measured: bool):
    from warp_lab.db.session import get_session

    with get_session() as session:
        if measured:
            with use_ftl_measure("navigation", CHEAP, cache=True):
                s = run_search(
                    session,
                    SearchMode.random,
                    6,
                    ("modified_gravity_sandbox", "dynamic_pulse"),
                    grid=GRID,
                    seed=11,
                )
        else:
            s = run_search(
                session,
                SearchMode.random,
                6,
                ("modified_gravity_sandbox", "dynamic_pulse"),
                grid=GRID,
                seed=11,
            )
        return s.run_id


def test_cli_pareto_ranks_a_run_and_states_which_ftl_term_it_used():
    run_id = _make_run(measured=False)
    r = runner.invoke(app, ["pareto", str(run_id), "--points", "16", "--format", "json"])
    assert r.exit_code == 0, r.stdout
    data = json.loads(r.stdout)
    assert data["ftl_term"] == "declared" and data["n_rescored"] >= 1 and data["n_front"] >= 1
    assert any("DECLARED" in c for c in data["caveats"]) and any("not a global" in c for c in data["caveats"])
    rows = data["rows"]
    assert [x["rank"] for x in rows] == sorted(x["rank"] for x in rows)  # best front first
    assert all(x["on_front"] == (x["rank"] == 0) for x in rows)
    front = [x for x in rows if x["on_front"]]  # nobody in the front is dominated by another front member
    keys = [(x["ftl_ratio"], x["joules"], x["nec_integral"]) for x in front]
    for a in keys:
        for b in keys:
            better_or_equal = b[0] >= a[0] and b[1] <= a[1] and b[2] <= a[2]
            assert not (better_or_equal and b != a)  # no front member dominates another
    only = runner.invoke(
        app, ["pareto", str(run_id), "--points", "16", "--top", "3", "--front-only", "--format", "json"]
    )
    d2 = json.loads(only.stdout)
    assert d2["n_rescored"] <= 3 and all(x["rank"] == 0 for x in d2["rows"])
    table = runner.invoke(app, ["pareto", str(run_id), "--points", "16"])
    assert table.exit_code == 0 and "non-dominated" in table.stdout and "DECLARED" in table.stdout
    assert runner.invoke(app, ["pareto", "999999", "--points", "16"]).exit_code == 1


def test_cli_pareto_replays_a_measured_ftl_run():
    run_id = _make_run(measured=True)
    r = runner.invoke(app, ["pareto", str(run_id), "--points", "16", "--format", "json"])
    assert r.exit_code == 0, r.stdout
    data = json.loads(r.stdout)
    assert data["ftl_term"] == "measured" and not any("DECLARED" in c for c in data["caveats"])


def test_ui_pareto_page_computes_and_shows_ranks():
    _make_run(measured=False)
    at = AppTest.from_file(str(UI_DIR / "pages" / "5_Pareto.py"))
    at.run(timeout=90)
    assert not at.exception
    next(b for b in at.button if b.label == "Compute Pareto ranks").click().run(timeout=120)
    assert not at.exception
    assert len(at.dataframe) == 1 and "rank" in at.dataframe[0].value.columns
    assert any("DECLARED" in w.value for w in at.warning)
    assert any("non-dominated" in m.value for m in at.markdown)


# --- hypervolume -----------------------------------------------------------------------------


def test_hypervolume_matches_hand_computed_cases():
    from warp_lab.search.pareto import hypervolume_2d, hypervolume_3d

    assert hypervolume_2d([(2.0, 3.0)], (0.0, 0.0)) == pytest.approx(6.0)
    assert hypervolume_2d([(2.0, 1.0), (1.0, 2.0)], (0.0, 0.0)) == pytest.approx(3.0)  # 2 + 2 - 1 overlap
    assert hypervolume_3d([(2.0, 2.0, 2.0)], (0.0, 0.0, 0.0)) == pytest.approx(8.0)
    assert hypervolume_3d([(2.0, 1.0, 1.0), (1.0, 2.0, 1.0)], (0.0, 0.0, 0.0)) == pytest.approx(3.0)
    two_dominated = [(2.0, 2.0, 2.0), (1.0, 1.0, 1.0)]  # a dominated point adds nothing
    assert hypervolume_3d(two_dominated, (0.0, 0.0, 0.0)) == pytest.approx(8.0)
    assert hypervolume_3d([], (0.0, 0.0, 0.0)) == 0.0
    assert hypervolume_3d([(1.0, 1.0, 1.0)], (1.0, 0.0, 0.0)) == 0.0  # not strictly above the reference
    assert hypervolume_3d([(3.0, 3.0, 3.0)], (1.0, 1.0, 1.0)) == pytest.approx(8.0)  # shifted reference


def test_hypervolume_3d_agrees_with_monte_carlo_and_is_monotone():
    from warp_lab.search.pareto import hypervolume_3d

    rng = np.random.default_rng(7)
    pts = [tuple(rng.uniform(0.2, 1.0, 3)) for _ in range(12)]
    ref = (0.0, 0.0, 0.0)
    exact = hypervolume_3d(pts, ref)
    samples = rng.uniform(0.0, 1.0, size=(200_000, 3))
    covered = np.zeros(len(samples), dtype=bool)
    for p in np.array(pts):
        covered |= np.all(samples < p, axis=1)
    assert exact == pytest.approx(covered.mean(), abs=0.01)  # the unit cube has volume 1
    for k in range(1, len(pts)):  # adding points never shrinks the volume
        assert hypervolume_3d(pts[:k], ref) <= hypervolume_3d(pts[: k + 1], ref) + 1e-12
