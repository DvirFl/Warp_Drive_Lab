"""search/rescore.py and `warp-lab rescore`: re-scoring a search's finalists on a fresh, larger grid."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sqlmodel import select
from typer.testing import CliRunner

from warp_lab.cli import app
from warp_lab.db.models import Run, Score
from warp_lab.db.repositories import create_run
from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import EvaluationGrid
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.search.dispatch import SearchMode, run_search
from warp_lab.search.rescore import (
    DEFAULT_EXTENT,
    DEFAULT_POINTS,
    VALIDATION_SEED,
    Rescored,
    rescore_candidates,
    rescore_note,
    rescore_run,
    run_grid_info,
    top_finalists,
    validation_grid,
    validation_grid_for_run,
)

runner = CliRunner()
GRID = EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3)


@pytest.fixture(scope="module", autouse=True)
def isolated_db(tmp_path_factory):
    """The CLI tests below run real commands against the module-level engine; point it at a temp DB so the
    suite never writes into data/warp_lab.db (same pattern as test_cli.py / test_ui.py)."""
    import warp_lab.db.session as db_session_module

    original_engine = db_session_module.engine
    tmp_dir = tmp_path_factory.mktemp("rescore_test_db")
    db_session_module.engine = db_session_module.create_engine(
        f"sqlite:///{tmp_dir}/test.db", connect_args={"check_same_thread": False}
    )
    yield
    db_session_module.engine = original_engine


def _finalists(n=4, seed=1):
    rng = np.random.default_rng(seed)
    fams = ("dynamic_pulse", "proper_distance_shortcut", "non_alcubierre_adm", "alcubierre_benchmark")
    return [(f, sample_candidate(f, rng), 0.5 - 0.1 * i) for i, f in enumerate(fams[:n])]


def test_validation_grid_is_a_different_larger_importance_grid():
    g = validation_grid()
    assert isinstance(g, ImportanceGridSpec) and g.n_points == DEFAULT_POINTS == 256
    assert g.seed == VALIDATION_SEED
    assert VALIDATION_SEED not in (0, 12345)  # distinct from the selection and held-out grids
    custom = validation_grid(64, seed=5)
    assert custom.n_points == 64 and custom.seed == 5


def test_rescore_candidates_sorts_best_first_and_keeps_the_original_rank_and_drop():
    out = rescore_candidates(_finalists(), grid=GRID)
    assert [r.rescored_fitness for r in out] == sorted((r.rescored_fitness for r in out), reverse=True)
    assert sorted(r.original_rank for r in out) == [1, 2, 3, 4]
    for r in out:
        assert isinstance(r, Rescored) and r.drop == pytest.approx(r.selection_fitness - r.rescored_fitness)
    first = max(out, key=lambda r: r.selection_fitness)
    assert first.original_rank == 1


def test_a_candidate_the_cheap_grid_overstates_gets_a_large_positive_drop():
    """An Alcubierre bubble scores ~0 energy on the default uniform grid (it misses the wall) but not on an
    importance grid: claiming a high selection fitness then re-scoring exposes it."""
    from warp_lab.physics.scoring import score_candidate
    from warp_lab.search.evolutionary import aggregate_fitness

    alc = AlcubierreCandidate({"v_s": 2.0, "radius": 1.0, "sigma": 8.0})
    blind = aggregate_fitness(score_candidate(alc, grid=EvaluationGrid(0.0, 10.0, 5)))
    grid = ImportanceGridSpec(n_points=128, seed=3)
    (r,) = rescore_candidates([("alcubierre_benchmark", alc, blind)], grid=grid)
    assert r.drop > 0.3  # the blind grid overstated it by a lot


def test_top_finalists_picks_the_highest_selection_fitness_and_validates_k():
    items = [("a", object(), 0.1), ("b", object(), 0.9), ("c", object(), 0.5)]
    assert [t[0] for t in top_finalists(items, 2)] == ["b", "c"]
    assert [t[0] for t in top_finalists(items, 10)] == ["b", "c", "a"]
    with pytest.raises(ValueError, match="top_k"):
        top_finalists(items, 0)


def test_rescore_run_rebuilds_stored_candidates_ranks_by_stored_fitness_and_writes_nothing(session):
    summary = run_search(
        session, SearchMode.random, 6, ("alcubierre_benchmark", "dynamic_pulse"), grid=GRID, seed=2
    )
    before = len(session.exec(select(Score)).all())
    out = rescore_run(session, summary.run_id, top_k=3, grid=ImportanceGridSpec(n_points=32, seed=9))
    assert len(out) == 3 and all(r.candidate_id is not None for r in out)
    assert sorted(r.original_rank for r in out) == [1, 2, 3]
    sel = sorted((r.selection_fitness for r in out), reverse=True)
    assert [r.selection_fitness for r in sorted(out, key=lambda r: r.original_rank)] == sel
    assert len(session.exec(select(Score)).all()) == before  # no DB writes


def test_rescore_run_errors_on_a_run_without_candidates(session):
    with pytest.raises(ValueError, match="no stored candidates"):
        rescore_run(session, 99999)


# --- CLI ---------------------------------------------------------------------------------------------------


def _seed_run():
    r = runner.invoke(
        app,
        ["run-random", "--n", "6", "--grid-n", "3", "--grid-extent", "4", "--seed", "4",
         "--families", "alcubierre_benchmark,dynamic_pulse"],
    )  # fmt: skip
    assert r.exit_code == 0, r.stdout
    return int(r.stdout.split("Run ")[1].split(" ")[0])


def test_cli_rescore_prints_a_table_and_the_best_candidate():
    run_id = _seed_run()
    r = runner.invoke(app, ["rescore", str(run_id), "--top", "3", "--points", "32"])
    assert r.exit_code == 0, r.stdout
    assert "re-scored on 32 fresh points" in r.stdout and "Best after re-scoring: candidate" in r.stdout


def test_cli_rescore_json_is_strict_and_consistent():
    run_id = _seed_run()
    r = runner.invoke(app, ["rescore", str(run_id), "--top", "3", "--points", "32", "--format", "json"])
    assert r.exit_code == 0, r.stdout
    data = json.loads(r.stdout, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert data["validation_points"] == 32 and data["pick"] == data["results"][0]["candidate_id"]
    assert len(data["results"]) == 3
    for row in data["results"]:
        assert row["drop"] == pytest.approx(row["selection_fitness"] - row["rescored_fitness"])
    assert [x["rescored_fitness"] for x in data["results"]] == sorted(
        (x["rescored_fitness"] for x in data["results"]), reverse=True
    )


def test_cli_rescore_unknown_run_fails_cleanly():
    r = runner.invoke(app, ["rescore", "999999"])
    assert r.exit_code == 1 and "no stored candidates" in r.stdout
    j = runner.invoke(app, ["rescore", "999999", "--format", "json"])
    assert j.exit_code == 1 and j.stdout.strip() == ""  # JSON mode: error on stderr only
    assert runner.invoke(app, ["rescore", "1", "--top", "0"]).exit_code != 0


# --- grid awareness: record the selection grid, validate on the run's own box, flag incomparable grids ---


def test_runs_record_the_grid_they_were_scored_on(session):
    uni = run_search(session, SearchMode.random, 3, ("dynamic_pulse",), grid=GRID, seed=1)
    spec = ImportanceGridSpec(half_extent=4.0, n_points=27, seed=5)
    imp = run_search(session, SearchMode.random, 3, ("dynamic_pulse",), grid=spec, seed=1)
    uniform = {"kind": "uniform", "half_extent": 3.0, "n_per_axis": 3}
    assert session.get(Run, uni.run_id).config["grid"] == uniform
    assert session.get(Run, imp.run_id).config["grid"] == {
        "kind": "importance", "half_extent": 4.0, "n_points": 27, "seed": 5,
        "weighted_features": False, "truncate_bumps": False,
    }  # fmt: skip


def test_run_grid_info_reads_library_api_and_legacy_configs():
    stored = {"grid": {"kind": "uniform", "half_extent": 2.0, "n_per_axis": 4}}
    assert run_grid_info(stored)["half_extent"] == 2.0
    api = run_grid_info({"grid_mode": "importance", "grid_extent": 5.0, "grid_n": 3})
    assert api["kind"] == "importance" and api["half_extent"] == 5.0 and api["n_points"] == 27
    assert run_grid_info({"grid_mode": "uniform", "grid_extent": 5.0, "grid_n": 3}) == {
        "kind": "uniform", "half_extent": 5.0, "n_per_axis": 3}  # fmt: skip
    assert run_grid_info({"n": 5}) is None and run_grid_info(None) is None and run_grid_info({}) is None


def test_validation_grid_for_run_uses_the_runs_own_box_and_defaults_to_3_for_legacy_runs(session):
    cfg = {"grid": {"kind": "uniform", "half_extent": 7.0, "n_per_axis": 3}}
    run = create_run(session, name="x", search_mode="random", config=cfg)
    grid, info = validation_grid_for_run(session, int(run.id), 64, seed=11)
    assert isinstance(grid, ImportanceGridSpec)
    assert (grid.half_extent, grid.n_points, grid.seed) == (7.0, 64, 11)
    assert info["kind"] == "uniform"
    legacy = create_run(session, name="old", search_mode="random", config={"n": 4})
    grid, info = validation_grid_for_run(session, int(legacy.id))
    assert grid.half_extent == DEFAULT_EXTENT == 3.0 and info is None
    assert validation_grid_for_run(session, 987654)[1] is None  # unknown run: no crash, defaults


def test_rescore_note_flags_incomparable_selection_grids_only():
    val = ImportanceGridSpec(half_extent=3.0, n_points=256, seed=VALIDATION_SEED)
    imp = {"kind": "importance", "half_extent": 3.0, "n_points": 27, "seed": 0}
    assert rescore_note(imp, val) is None
    assert "not an independent check" in rescore_note({**imp, "seed": VALIDATION_SEED}, val)
    uniform = rescore_note({"kind": "uniform", "half_extent": 10.0, "n_per_axis": 5}, val)
    assert "5^3 uniform" in uniform and "mixes grid differences" in uniform
    assert "did not record" in rescore_note(None, val)
    sampled = {"kind": "sampled", "half_extent": 3.0, "n_points": 20}
    assert "20-point sampled" in rescore_note(sampled, val)


def test_cli_rescore_on_a_uniform_run_validates_on_its_box_and_warns():
    run_id = _seed_run()  # uniform 3^3 grid, half-extent 4
    r = runner.invoke(app, ["rescore", str(run_id), "--top", "2", "--points", "32"])
    assert r.exit_code == 0, r.stdout
    assert "Note:" in r.stdout and "uniform" in r.stdout
    j = runner.invoke(app, ["rescore", str(run_id), "--top", "2", "--points", "32", "--format", "json"])
    data = json.loads(j.stdout)
    assert data["validation_half_extent"] == 4.0 and data["selection_grid"]["kind"] == "uniform"
    assert "mixes grid differences" in data["note"]


def test_cli_rescore_on_an_importance_run_has_no_note():
    r = runner.invoke(
        app,
        ["run-random", "--n", "6", "--grid-n", "3", "--grid-extent", "4", "--grid-mode", "importance",
         "--seed", "4", "--families", "alcubierre_benchmark,dynamic_pulse"],
    )  # fmt: skip
    run_id = int(r.stdout.split("Run ")[1].split(" ")[0])
    out = runner.invoke(app, ["rescore", str(run_id), "--top", "2", "--points", "32", "--format", "json"])
    data = json.loads(out.stdout)
    assert data["note"] is None and data["selection_grid"]["kind"] == "importance"
    assert data["validation_half_extent"] == 4.0


def test_run_random_rescore_top_prints_the_rescored_pick_and_validates_its_option():
    args = ["run-random", "--n", "6", "--grid-n", "3", "--grid-extent", "4", "--seed", "4",
            "--families", "alcubierre_benchmark,dynamic_pulse"]  # fmt: skip
    plain = runner.invoke(app, args)
    assert plain.exit_code == 0 and "Best after re-scoring" not in plain.stdout
    with_rescore = runner.invoke(app, [*args, "--rescore-top", "3", "--rescore-points", "32"])
    assert with_rescore.exit_code == 0, with_rescore.stdout
    assert "re-scored on 32 fresh points" in with_rescore.stdout
    assert "Best after re-scoring: candidate" in with_rescore.stdout
    assert runner.invoke(app, [*args, "--rescore-top", "0"]).exit_code == 0
    assert runner.invoke(app, [*args, "--rescore-top", "-1"]).exit_code != 0  # min=0


# --- energy-scale CLI ---------------------------------------------------------------------------------------


def test_cli_energy_scale_reports_physical_energy_budget_and_caveats():
    run_id = _seed_run()
    r = runner.invoke(app, ["energy-scale", str(run_id), "--length-m", "10", "--top", "3", "--points", "32"])
    assert r.exit_code == 0, r.stdout
    flat = " ".join(r.stdout.split())  # rich wraps at 80 columns: compare on whitespace-normalized text
    assert "physical energy at L = 10 m" in flat and "Eulerian" in flat
    assert "needs a dimensionless Eulerian integral" in flat and "6.2e+20" in flat
    assert "DECLARED" in flat and "Barzegar" in flat and "semiclassical" in flat


def test_cli_energy_scale_json_matches_the_conversion():
    from warp_lab.energy_scale import required_integral
    from warp_lab.units import UnitConverter

    run_id = _seed_run()
    args = ["energy-scale", str(run_id), "--length-m", "4", "--top", "3", "--points", "32"]
    args += ["--format", "json"]
    out = runner.invoke(app, args)
    assert out.exit_code == 0, out.stdout
    data = json.loads(out.stdout)
    assert data["length_m"] == 4.0 and data["budget_j"] == 620e18
    assert data["required_integral"] == pytest.approx(required_integral(620e18, 4.0))
    assert len(data["rows"]) == 3 and len(data["caveats"]) == 3
    conv = UnitConverter(length_scale_m=4.0)
    for row in data["rows"]:
        expected = conv.energy_to_si_joules(row["eulerian_integral"])
        assert row["joules"] == pytest.approx(expected, rel=1e-9, abs=1e-30)
        assert isinstance(row["pareto"], bool) and isinstance(row["superluminal"], bool)


def test_cli_energy_scale_rejects_bad_input_and_unknown_runs():
    assert runner.invoke(app, ["energy-scale", "987654"]).exit_code == 1
    run_id = _seed_run()
    assert runner.invoke(app, ["energy-scale", str(run_id), "--length-m", "0"]).exit_code != 0
    assert runner.invoke(app, ["energy-scale", str(run_id), "--top", "0"]).exit_code != 0


def _run_cli(*extra):
    r = runner.invoke(
        app,
        ["run-random", "--n", "4", "--grid-n", "3", "--grid-extent", "4", "--seed", "5",
         "--families", "dynamic_pulse", *extra],
    )  # fmt: skip
    assert r.exit_code == 0, r.stdout
    from warp_lab.db.session import get_session

    run_id = int(r.stdout.split("Run ")[1].split(" ")[0])
    with get_session() as s:
        return r.stdout, dict(s.get(Run, run_id).config["grid"])


def test_cli_sparse_lhs_uses_the_promoted_grid_unless_told_otherwise():
    out, grid = _run_cli("--sampler", "lhs", "--sparse")
    assert "default grid for sparse LHS" in out and "is EXPERIMENTAL (promoted only" not in out
    assert grid["kind"] == "importance" and grid["weighted_features"] and grid["truncate_bumps"]
    out, grid = _run_cli("--sampler", "lhs", "--sparse", "--grid-mode", "uniform")
    assert "default grid for sparse LHS" not in out and grid["kind"] == "uniform"
    out, grid = _run_cli("--sampler", "lhs")  # not sparse: the old default
    assert grid["kind"] == "uniform"
    out, grid = _run_cli()  # random: the old default
    assert grid["kind"] == "uniform"
