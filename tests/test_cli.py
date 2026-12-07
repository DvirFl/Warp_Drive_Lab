"""CLI tests, via Typer's CliRunner. Previously 0% covered — this file
was the single biggest gap ``pytest-cov`` found (205 statements in
cli.py, none exercised by the automated suite; only manually smoke-
tested during development).

Isolation: like test_ui.py, CLI commands call ``init_db()``/
``get_session()`` directly with no dependency-injection seam (unlike the
API), so this file uses the same module-scoped engine-swap pattern —
documented there as the accepted approach for exactly this situation.
"""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from warp_lab.cli import app

runner = CliRunner()


@pytest.fixture(scope="module", autouse=True)
def isolated_db(tmp_path_factory):
    import warp_lab.db.session as db_session_module

    original_engine = db_session_module.engine
    tmp_dir = tmp_path_factory.mktemp("cli_test_db")
    db_session_module.engine = db_session_module.create_engine(
        f"sqlite:///{tmp_dir}/test.db", connect_args={"check_same_thread": False}
    )
    yield
    db_session_module.engine = original_engine


def test_seed_creates_tables():
    result = runner.invoke(app, ["seed"])
    assert result.exit_code == 0
    assert "initialized" in result.stdout.lower()


def test_validate_alcubierre_reproduces_known_results():
    result = runner.invoke(app, ["validate-alcubierre"])
    assert result.exit_code == 0
    # The three textbook results this whole pipeline is validated against.
    assert "passed: True" in result.stdout
    assert "HORIZON-LIKE" not in result.stdout or "clear" in result.stdout.lower()


def test_validate_alcubierre_shows_horizon_for_superluminal():
    result = runner.invoke(app, ["validate-alcubierre", "--v-s", "3.0"])
    assert result.exit_code == 0
    assert "HORIZON-LIKE" in result.stdout


def test_run_random_generates_and_saves_candidates():
    result = runner.invoke(
        app, ["run-random", "--n", "6", "--grid-n", "3", "--grid-extent", "3", "--seed", "1"]
    )
    assert result.exit_code == 0
    assert "generated=6" in result.stdout
    assert "saved=" in result.stdout


def test_report_after_run_random_shows_candidates():
    runner.invoke(app, ["run-random", "--n", "6", "--grid-n", "3", "--grid-extent", "3", "--seed", "2"])
    result = runner.invoke(app, ["report", "--top", "3"])
    assert result.exit_code == 0
    assert "effective_ftl_ratio" in result.stdout


def test_report_rejects_unknown_order_by():
    result = runner.invoke(app, ["report", "--order-by", "not_a_real_field"])
    assert result.exit_code == 1
    assert "must be one of" in result.stdout


def test_show_displays_candidate_detail():
    runner.invoke(app, ["run-random", "--n", "3", "--grid-n", "3", "--grid-extent", "3", "--seed", "3"])
    result = runner.invoke(app, ["show", "1"])
    assert result.exit_code == 0
    assert "Score" in result.stdout


def test_show_unknown_id_exits_nonzero():
    result = runner.invoke(app, ["show", "999999"])
    assert result.exit_code == 1
    assert "No candidate" in result.stdout


def test_ingest_literature_populates_and_scores():
    result = runner.invoke(app, ["ingest-literature"])
    assert result.exit_code == 0
    assert "natario_2002" in result.stdout
    assert "van_den_broeck_1999" in result.stdout


def test_compare_literature_runs_after_ingest():
    result = runner.invoke(app, ["compare-literature"])
    assert result.exit_code == 0
    assert "alcubierre" in result.stdout.lower()
    assert "natario" in result.stdout.lower()


def test_train_surrogate_and_prefilter_demo_roundtrip(tmp_path):
    model_path = str(tmp_path / "surrogate.joblib")
    runner.invoke(app, ["run-random", "--n", "40", "--grid-n", "3", "--grid-extent", "3", "--seed", "5"])

    train_result = runner.invoke(app, ["train-surrogate", "--model-path", model_path])
    assert train_result.exit_code == 0
    assert "Saved to" in train_result.stdout

    demo_result = runner.invoke(
        app,
        [
            "prefilter-demo", "--model-path", model_path,
            "--n", "15", "--top-k", "5", "--grid-n", "3", "--grid-extent", "3",
        ],
    )
    assert demo_result.exit_code == 0
    assert "recall@5" in demo_result.stdout


def test_train_surrogate_fails_gracefully_on_empty_db(tmp_path):
    from sqlmodel import create_engine

    import warp_lab.db.session as db_session_module

    # A genuinely empty DB, isolated from the other tests in this module.
    empty_engine = create_engine(
        f"sqlite:///{tmp_path}/empty.db", connect_args={"check_same_thread": False}
    )
    original = db_session_module.engine
    db_session_module.engine = empty_engine
    try:
        result = runner.invoke(app, ["train-surrogate", "--model-path", str(tmp_path / "s.joblib")])
        assert result.exit_code == 1
        assert "run `run-random`" in result.stdout or "run-random" in result.stdout
    finally:
        db_session_module.engine = original


def test_prefilter_demo_without_trained_model_fails_gracefully(tmp_path):
    result = runner.invoke(app, ["prefilter-demo", "--model-path", str(tmp_path / "nonexistent.joblib")])
    assert result.exit_code == 1
    assert "train-surrogate" in result.stdout


# --- D3: --format json ------------------------------------------------------


def _strict_json(text: str):
    """Parse rejecting NaN/Infinity, which are not valid JSON."""

    def _bad(name):
        raise ValueError(f"non-strict JSON constant {name}")

    return json.loads(text, parse_constant=_bad)


def test_report_json_is_strict_and_matches_table_ordering():
    runner.invoke(app, ["run-random", "--n", "6", "--grid-n", "3", "--grid-extent", "3", "--seed", "2"])
    result = runner.invoke(app, ["report", "--top", "3", "--valid-only", "--format", "json"])
    assert result.exit_code == 0
    data = _strict_json(result.stdout)  # nothing but JSON on stdout
    assert data["order_by"] == "effective_ftl_ratio"
    assert data["count"] == len(data["results"]) <= 3
    first = data["results"][0]
    assert {"id", "family", "label", "params", "created_at"} <= first["candidate"].keys()
    assert {"is_valid", "effective_ftl_ratio", "novelty_score"} <= first["score"].keys()
    assert "candidate_id" not in first["score"]
    ratios = [r["score"]["effective_ftl_ratio"] for r in data["results"]]
    assert ratios == sorted(ratios, reverse=True)


def test_report_json_empty_result_is_valid_json_not_an_error():
    result = runner.invoke(app, ["report", "--top", "0", "--format", "json"])
    assert result.exit_code == 0
    assert _strict_json(result.stdout) == {
        "order_by": "effective_ftl_ratio", "valid_only": True, "count": 0, "results": [],
    }  # fmt: skip


def test_report_json_bad_order_by_fails_without_polluting_stdout():
    result = runner.invoke(app, ["report", "--order-by", "nope", "--format", "json"])
    assert result.exit_code == 1
    assert result.stdout.strip() == ""


def test_show_json_and_unknown_id():
    runner.invoke(app, ["run-random", "--n", "3", "--grid-n", "3", "--grid-extent", "3", "--seed", "3"])
    result = runner.invoke(app, ["show", "1", "--format", "json"])
    assert result.exit_code == 0
    data = _strict_json(result.stdout)
    assert data["candidate"]["id"] == 1
    assert data["score"]["is_valid"] in (True, False)

    missing = runner.invoke(app, ["show", "999999", "--format", "json"])
    assert missing.exit_code == 1
    assert missing.stdout.strip() == ""


def test_compare_literature_json_has_full_score_per_metric():
    result = runner.invoke(app, ["compare-literature", "--format", "json"])
    assert result.exit_code == 0
    data = _strict_json(result.stdout)
    names = [r["metric"] for r in data["results"]]
    assert names[0].startswith("alcubierre")
    assert "natario_2002" in names
    assert data["grid"]["n_per_axis"] == 5
    score = data["results"][0]["score"]
    assert {"negative_energy_integral", "validation", "grid_points_evaluated"} <= score.keys()


def test_table_format_is_still_the_default():
    result = runner.invoke(app, ["report", "--top", "2"])
    assert result.exit_code == 0
    assert "Top 2 by" in result.stdout


# --- C5: --grid-mode importance ------------------------------------------------


def test_compare_literature_importance_mode_sees_the_wall_that_uniform_sees_only_faintly():
    uniform = _strict_json(runner.invoke(app, ["compare-literature", "--format", "json"]).stdout)
    result = runner.invoke(app, ["compare-literature", "--format", "json", "--grid-mode", "importance"])
    assert result.exit_code == 0
    imp = _strict_json(result.stdout)
    assert imp["grid"]["mode"] == "importance" and uniform["grid"]["mode"] == "uniform"
    assert imp["grid"]["n_per_axis"] == 5  # D3 contract key preserved
    alc_u = uniform["results"][0]["score"]["negative_energy_integral"]
    alc_i = imp["results"][0]["score"]["negative_energy_integral"]
    assert alc_i > 1000 * max(alc_u, 1e-12)  # uniform 5^3 over +-3 gives ~5e-5; converged is ~1.16
    assert alc_i == pytest.approx(1.156, rel=0.15)


def test_run_random_accepts_importance_grid_mode():
    result = runner.invoke(
        app,
        ["run-random", "--n", "4", "--grid-n", "3", "--grid-extent", "4", "--seed", "5",
         "--grid-mode", "importance"],
    )  # fmt: skip
    assert result.exit_code == 0, result.stdout
    assert "complete" in result.stdout


def test_bad_grid_mode_is_rejected():
    assert runner.invoke(app, ["run-random", "--grid-mode", "nope"]).exit_code != 0


# --- D1: --sampler lhs -----------------------------------------------------------


def test_run_random_sampler_lhs_runs_and_skips_minkowski_with_a_note():
    result = runner.invoke(
        app,
        ["run-random", "--sampler", "lhs", "--n", "8", "--grid-n", "3", "--grid-extent", "4",
         "--seed", "6", "--families", "alcubierre_benchmark,minkowski,dynamic_pulse"],
    )  # fmt: skip
    assert result.exit_code == 0, result.stdout
    assert "skipping minkowski" in result.stdout
    assert "generated=8" in result.stdout
    assert "minkowski:" not in result.stdout.split("valid count per family:")[1]


def test_run_random_sampler_lhs_with_only_unsupported_families_fails():
    result = runner.invoke(app, ["run-random", "--sampler", "lhs", "--families", "minkowski"])
    assert result.exit_code == 1
    assert "supports none of" in result.stdout


def test_bad_sampler_is_rejected():
    assert runner.invoke(app, ["run-random", "--sampler", "sobol"]).exit_code != 0


# --- D2: --sampler evolve -----------------------------------------------------------


def test_run_random_sampler_evolve_runs_reports_fitness_and_warns_on_uniform_grid():
    result = runner.invoke(
        app,
        ["run-random", "--sampler", "evolve", "--population", "3", "--n", "7", "--grid-n", "3",
         "--grid-extent", "4", "--seed", "7", "--families", "alcubierre_benchmark,minkowski,dynamic_pulse"],
    )  # fmt: skip
    assert result.exit_code == 0, result.stdout
    assert "skipping minkowski" in result.stdout
    assert "hide their exotic energy" in result.stdout  # uniform grid + evolve
    assert "generated=7" in result.stdout and "best aggregate fitness=" in result.stdout


def test_evolve_with_importance_grid_does_not_warn():
    result = runner.invoke(
        app,
        ["run-random", "--sampler", "evolve", "--population", "3", "--n", "3", "--grid-n", "3",
         "--grid-extent", "4", "--seed", "8", "--grid-mode", "importance",
         "--families", "alcubierre_benchmark"],
    )  # fmt: skip
    assert result.exit_code == 0, result.stdout
    assert "hide their exotic energy" not in result.stdout


def test_evolve_with_only_unsupported_families_fails():
    result = runner.invoke(app, ["run-random", "--sampler", "evolve", "--families", "minkowski"])
    assert result.exit_code == 1 and "supports none of" in result.stdout


# --- tensor backend --------------------------------------------------------------------------------


def test_compare_literature_autodiff_scores_all_three_metrics_and_matches_numeric():
    pytest.importorskip("jax")
    num = _strict_json(runner.invoke(app, ["compare-literature", "--format", "json"]).stdout)
    result = runner.invoke(app, ["compare-literature", "--format", "json", "--backend", "autodiff"])
    assert result.exit_code == 0, result.stdout
    ad = _strict_json(result.stdout)
    assert [r["metric"] for r in ad["results"]] == [r["metric"] for r in num["results"]]
    for a, n in zip(ad["results"], num["results"], strict=True):
        assert a["score"]["curvature_max"] == pytest.approx(n["score"]["curvature_max"], rel=1e-3, abs=1e-6)


def test_run_random_autodiff_rejects_families_without_a_twin_before_running(no_pulse_twin):
    pytest.importorskip("jax")
    args = ["run-random", "--backend", "autodiff", "--families", "dynamic_pulse", "--n", "2"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "no JAX twin" in result.stdout and "dynamic_pulse" in result.stdout


def test_run_random_auto_backend_handles_a_mixed_family_search():
    result = runner.invoke(
        app,
        ["run-random", "--backend", "auto", "--n", "4", "--grid-n", "3", "--grid-extent", "4", "--seed", "9",
         "--families", "alcubierre_benchmark,dynamic_pulse"],
    )  # fmt: skip
    assert result.exit_code == 0, result.stdout
    assert "generated=4" in result.stdout


def test_bad_backend_value_is_rejected():
    assert runner.invoke(app, ["run-random", "--backend", "fortran"]).exit_code != 0


# --- evolve restarts ---------------------------------------------------------------------------------------


def test_run_random_evolve_with_restarts_runs_and_warns_that_short_restarts_rarely_converge():
    result = runner.invoke(
        app,
        ["run-random", "--sampler", "evolve", "--population", "3", "--restarts", "2", "--n", "12",
         "--grid-n", "3", "--grid-extent", "4", "--seed", "3", "--grid-mode", "importance",
         "--families", "alcubierre_benchmark,dynamic_pulse"],
    )  # fmt: skip
    assert result.exit_code == 0, result.stdout
    assert "generated=12" in result.stdout and "best aggregate fitness=" in result.stdout
    assert "Prefer fewer, longer restarts" in result.stdout  # 6 evaluations per restart is short


def test_run_random_rejects_restarts_that_cannot_be_honored():
    r1 = runner.invoke(app, ["run-random", "--sampler", "random", "--restarts", "2", "--n", "6"])
    assert r1.exit_code == 1 and "only to the evolve" in r1.stdout
    r2 = runner.invoke(app, ["run-random", "--sampler", "evolve", "--restarts", "3", "--n", "10"])
    assert r2.exit_code == 1 and "fewer than the population" in r2.stdout
    assert runner.invoke(app, ["run-random", "--restarts", "0"]).exit_code != 0  # typer min=1


# --- sparse LHS ---------------------------------------------------------------------------------------------


def test_run_random_sparse_lhs_runs_and_prints_what_it_buys():
    result = runner.invoke(
        app,
        ["run-random", "--sampler", "lhs", "--sparse", "--n", "8", "--grid-n", "3", "--grid-extent", "4",
         "--seed", "3", "--grid-mode", "importance", "--families", "proper_distance_shortcut"],
    )  # fmt: skip
    assert result.exit_code == 0, result.stdout
    assert "sparse LHS" in result.stdout and "half its spread" in result.stdout
    assert "generated=8" in result.stdout


def test_run_random_rejects_sparse_for_other_samplers():
    for sampler in ("random", "evolve"):
        r = runner.invoke(app, ["run-random", "--sampler", sampler, "--sparse", "--n", "6"])
        assert r.exit_code == 1 and "only to the lhs" in r.stdout
    assert "--sparse" in runner.invoke(app, ["run-random", "--help"]).stdout


# --- importance_weighted grid mode ------------------------------------------------------------------------


def _weighted_args(*extra):
    return ["run-random", "--sampler", "lhs", "--sparse", "--n", "6", "--grid-n", "3", "--grid-extent", "4",
            "--seed", "3", "--grid-mode", "importance_weighted",
            "--families", "proper_distance_shortcut", *extra]  # fmt: skip


def test_run_random_importance_weighted_warns_records_the_variant_and_rescores_comparably():
    result = runner.invoke(app, _weighted_args())
    assert result.exit_code == 0, result.stdout
    assert "EXPERIMENTAL" in result.stdout and "generated=6" in result.stdout
    run_id = int(result.stdout.split("Run ")[1].split(" ")[0])
    out = runner.invoke(app, ["rescore", str(run_id), "--top", "2", "--points", "32", "--format", "json"])
    data = json.loads(out.stdout)
    grid = data["selection_grid"]
    assert grid["kind"] == "importance" and grid["weighted_features"] and grid["truncate_bumps"]
    assert data["note"] is None  # validation is the baseline importance grid: comparable
    from warp_lab.cli import GridModeOption

    assert "importance_weighted" in GridModeOption.help and "EXPERIMENTAL" in GridModeOption.help


def test_importance_grid_mode_alone_does_not_warn_and_rejects_unknown_modes():
    base = ["run-random", "--n", "4", "--grid-n", "3", "--grid-extent", "4", "--seed", "3",
            "--families", "alcubierre_benchmark"]  # fmt: skip
    assert "EXPERIMENTAL" not in runner.invoke(app, [*base, "--grid-mode", "importance"]).stdout
    assert runner.invoke(app, [*base, "--grid-mode", "nonsense"]).exit_code != 0
