"""API tests (covers the API half of adapted spec test 8 — see
test_ui.py for the UI half). Uses FastAPI's TestClient, which runs
BackgroundTasks synchronously before returning control, so run-launch
and run-poll can be tested in a single request/response cycle without a
real event loop or sleeping.

Isolation: uses FastAPI's ``app.dependency_overrides`` to point every
``Depends(get_db)`` route at an isolated temp-file SQLite engine — the
idiomatic mechanism for this, and more robust than monkeypatching
``warp_lab.db.session.engine`` (which only works if every DB access
re-reads that module attribute rather than importing ``engine`` directly
— true today, but an easy thing for future code to get wrong silently).
Tables are created directly on the test engine in the fixture, and the
client is *not* used as a context manager, so the app's lifespan
(``init_db()`` on the real default engine, which dependency_overrides
can't reach since it isn't a per-request dependency) never runs — these
tests never touch the real data/warp_lab.db at all.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

ALCUBIERRE_PARAMS = {"v_s": 2.5, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0}
SMALL_GRID = {"grid_n": 3, "grid_extent": 3.0}


@pytest.fixture(scope="module")
def test_engine(tmp_path_factory):
    from sqlmodel import SQLModel, create_engine

    from warp_lab.db import models  # noqa: F401  (registers tables on SQLModel.metadata)

    tmp_dir = tmp_path_factory.mktemp("api_test_db")
    engine = create_engine(f"sqlite:///{tmp_dir}/test.db", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    return engine


@pytest.fixture
def client(test_engine):
    from sqlmodel import Session

    from warp_lab.api.deps import get_db
    from warp_lab.api.main import app

    def override_get_db():
        with Session(test_engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_families_lists_all_nine(client):
    from warp_lab.metrics.base import FAMILIES

    r = client.get("/families")
    assert r.status_code == 200
    names = {f["name"] for f in r.json()}
    assert names == set(FAMILIES)


def test_score_endpoint_rejects_unknown_family(client):
    r = client.post("/candidates/score", json={"family": "not_a_family", "params": {}, **SMALL_GRID})
    assert r.status_code == 422


def test_score_only_does_not_persist(client):
    before = client.get("/candidates").json()
    r = client.post(
        "/candidates/score",
        json={"family": "alcubierre_benchmark", "params": ALCUBIERRE_PARAMS, **SMALL_GRID},
    )
    assert r.status_code == 200
    after = client.get("/candidates").json()
    assert len(after) == len(before)


def test_score_endpoint_reproduces_alcubierre_ftl_ratio(client):
    """The same textbook result validated elsewhere (ftl_ratio == v_s for
    a rider on the bubble center), now through the HTTP layer."""
    r = client.post(
        "/candidates/score",
        json={"family": "alcubierre_benchmark", "params": ALCUBIERRE_PARAMS, **SMALL_GRID},
    )
    body = r.json()
    assert body["is_valid"] is True
    assert body["validation"]["passed"] is True
    assert body["effective_ftl_ratio"] == pytest.approx(ALCUBIERRE_PARAMS["v_s"], rel=1e-2)


def test_create_candidate_then_fetch_it(client):
    r = client.post(
        "/candidates",
        json={
            "family": "alcubierre_benchmark", "params": ALCUBIERRE_PARAMS,
            "label": "test-ac", **SMALL_GRID,
        },  # fmt: skip
    )
    assert r.status_code == 200
    body = r.json()
    cid = body["candidate"]["id"]
    assert body["candidate"]["family"] == "alcubierre_benchmark"
    assert body["candidate"]["params"]["v_s"] == ALCUBIERRE_PARAMS["v_s"]

    r2 = client.get(f"/candidates/{cid}")
    assert r2.status_code == 200
    assert r2.json()["candidate"]["id"] == cid
    assert r2.json()["score"]["effective_ftl_ratio"] == pytest.approx(body["score"]["effective_ftl_ratio"])


def test_get_unknown_candidate_is_404(client):
    r = client.get("/candidates/999999")
    assert r.status_code == 404


def test_leaderboard_ordering(client):
    for v_s in [1.2, 3.7, 2.1]:
        client.post(
            "/candidates",
            json={
                "family": "alcubierre_benchmark",
                "params": {**ALCUBIERRE_PARAMS, "v_s": v_s},
                **SMALL_GRID,
            },
        )
    r = client.get("/candidates", params={"order_by": "effective_ftl_ratio", "limit": 3})
    assert r.status_code == 200
    ftl_ratios = [c["params"]["v_s"] for c in r.json()[:3]]
    assert ftl_ratios == sorted(ftl_ratios, reverse=True)


def test_leaderboard_rejects_unknown_order_by(client):
    r = client.get("/candidates", params={"order_by": "not_a_field"})
    assert r.status_code == 422


def test_run_lifecycle_launch_and_poll(client):
    r = client.post(
        "/runs",
        json={
            "n": 6, "families": ["alcubierre_benchmark", "minkowski"],
            "seed": 11, **SMALL_GRID,
        },  # fmt: skip
    )
    assert r.status_code == 200
    run = r.json()
    assert run["status"] == "running"
    run_id = run["id"]

    # TestClient executes BackgroundTasks before returning control from the
    # POST above, so by the time we poll, the run should already be done.
    r2 = client.get(f"/runs/{run_id}")
    assert r2.status_code == 200
    polled = r2.json()
    assert polled["status"] == "completed"
    assert polled["n_generated"] == 6
    assert polled["n_valid"] == 6
    assert polled["best_candidate_id"] is not None


def test_run_rejects_unknown_family(client):
    r = client.post("/runs", json={"n": 3, "families": ["not_a_family"]})
    assert r.status_code == 422


def test_list_runs_includes_launched_run(client):
    r = client.post("/runs", json={"n": 2, "families": ["minkowski"], **SMALL_GRID})
    run_id = r.json()["id"]
    r2 = client.get("/runs")
    assert r2.status_code == 200
    assert any(run["id"] == run_id for run in r2.json())


def test_failed_background_run_is_discoverable_via_polling(client, monkeypatch, test_engine):
    """Regression test: a background run that raises must not leave the
    Run row stuck at status='running' forever with the failure only
    visible in server logs — see api/routes/runs.py's try/except.

    The handler deliberately still re-raises after recording the failure
    (so it also lands in server logs in production); under a real ASGI
    server that happens after the response is sent and doesn't affect
    the client, but TestClient runs background tasks inline as part of
    the same call, so the raise surfaces through the initiating POST
    here — expected, and the DB write (which happens before the raise)
    is what we're actually checking, via a direct query.
    """
    from sqlmodel import Session, select

    import warp_lab.search.random_valid as random_valid_module
    from warp_lab.db.models import Run

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated failure for test")

    monkeypatch.setattr(random_valid_module, "run_random_search", _boom)

    with pytest.raises(RuntimeError, match="simulated failure for test"):
        client.post(
            "/runs",
            json={"n": 3, "families": ["minkowski"], "run_name": "failure_test_run", **SMALL_GRID},
        )

    with Session(test_engine) as session:
        run = session.exec(select(Run).where(Run.name == "failure_test_run")).one()
        assert run.status == "failed"
        assert "simulated failure for test" in run.error_message


# --- search modes and grid modes through the API ----------------------------------------------


def test_launch_lhs_run_records_mode_and_config(client):
    r = client.post(
        "/runs",
        json={"n": 6, "families": ["alcubierre_benchmark", "dynamic_pulse"], "sampler": "lhs",
              "seed": 3, "run_name": "api_lhs", **SMALL_GRID},
    )  # fmt: skip
    assert r.status_code == 200
    polled = client.get(f"/runs/{r.json()['id']}").json()
    assert polled["status"] == "completed" and polled["n_generated"] == 6
    assert polled["search_mode"] == "latin_hypercube+novelty (API)"
    assert polled["config"]["sampler"] == "lhs" and polled["config"]["grid_mode"] == "uniform"
    assert polled["warnings"] == []


def test_lhs_without_explicit_families_drops_minkowski_but_explicit_minkowski_is_a_422(client):
    r = client.post("/runs", json={"n": 4, "sampler": "lhs", **SMALL_GRID})
    assert r.status_code == 200
    families = client.get(f"/runs/{r.json()['id']}").json()["config"]["families"]
    assert "minkowski" not in families and "alcubierre_benchmark" in families

    bad = client.post("/runs", json={"n": 4, "families": ["minkowski"], "sampler": "evolve", **SMALL_GRID})
    assert bad.status_code == 422 and "minkowski" in bad.json()["detail"]


def test_evolve_with_uniform_grid_reports_a_warning_on_launch_and_on_later_polls(client):
    r = client.post(
        "/runs",
        json={"n": 6, "families": ["alcubierre_benchmark"], "sampler": "evolve", "population": 3,
              **SMALL_GRID},
    )  # fmt: skip
    assert r.status_code == 200
    assert any("hide their exotic energy" in w for w in r.json()["warnings"])
    polled = client.get(f"/runs/{r.json()['id']}").json()
    assert polled["status"] == "completed" and polled["warnings"] == r.json()["warnings"]
    assert polled["config"]["population"] == 3


def test_evolve_with_importance_grid_runs_without_warning(client):
    r = client.post(
        "/runs",
        json={"n": 6, "families": ["alcubierre_benchmark", "dynamic_pulse"], "sampler": "evolve",
              "grid_mode": "importance", "population": 3, **SMALL_GRID},
    )  # fmt: skip
    assert r.status_code == 200 and r.json()["warnings"] == []
    polled = client.get(f"/runs/{r.json()['id']}").json()
    assert polled["status"] == "completed" and polled["config"]["grid_mode"] == "importance"


def test_random_search_accepts_importance_grid_mode(client):
    r = client.post(
        "/runs",
        json={"n": 4, "families": ["alcubierre_benchmark"], "grid_mode": "importance", **SMALL_GRID},
    )
    assert r.status_code == 200
    assert client.get(f"/runs/{r.json()['id']}").json()["status"] == "completed"


def test_invalid_sampler_grid_mode_and_population_are_rejected(client):
    for bad in ({"sampler": "sobol"}, {"grid_mode": "dense"}, {"population": 1}, {"population": 65}):
        assert client.post("/runs", json={"n": 3, **bad}).status_code == 422, bad


def test_failed_lhs_background_run_is_recorded_too(client, monkeypatch, test_engine):
    """The dispatcher resolves run_lhs_search at call time, so patching the module attribute works."""
    from sqlmodel import Session, select

    import warp_lab.search.latin_hypercube as lhs_module
    from warp_lab.db.models import Run

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated lhs failure")

    monkeypatch.setattr(lhs_module, "run_lhs_search", _boom)
    with pytest.raises(RuntimeError, match="simulated lhs failure"):
        client.post(
            "/runs",
            json={"n": 3, "families": ["alcubierre_benchmark"], "sampler": "lhs",
                  "run_name": "lhs_failure", **SMALL_GRID},
        )  # fmt: skip
    with Session(test_engine) as session:
        run = session.exec(select(Run).where(Run.name == "lhs_failure")).one()
        assert run.status == "failed" and "simulated lhs failure" in run.error_message


# --- tensor backend through the API -------------------------------------------------------------------


def test_run_with_auto_backend_completes_on_a_mixed_search_and_records_it(client):
    r = client.post(
        "/runs",
        json={"n": 4, "families": ["alcubierre_benchmark", "dynamic_pulse"], "tensor_backend": "auto",
              **SMALL_GRID},
    )
    assert r.status_code == 200
    polled = client.get(f"/runs/{r.json()['id']}").json()
    assert polled["status"] == "completed" and polled["config"]["tensor_backend"] == "auto"


def test_strict_autodiff_run_is_accepted_for_supported_families_and_422_otherwise(client, no_pulse_twin):
    pytest.importorskip("jax")
    ok = client.post(
        "/runs",
        json={"n": 3, "families": ["alcubierre_benchmark"], "tensor_backend": "autodiff", **SMALL_GRID},
    )
    assert ok.status_code == 200
    assert client.get(f"/runs/{ok.json()['id']}").json()["status"] == "completed"
    bad = client.post("/runs", json={"n": 3, "families": ["dynamic_pulse"], "tensor_backend": "autodiff"})
    assert bad.status_code == 422 and "no JAX twin" in bad.json()["detail"]


def test_score_endpoint_honors_the_backend_and_422s_on_unsupported_candidates(client, no_pulse_twin):
    pytest.importorskip("jax")
    params = {"v_s": 2.0, "radius": 1.0, "sigma": 8.0}
    base = {"family": "alcubierre_benchmark", "params": params, **SMALL_GRID}
    num = client.post("/candidates/score", json=base).json()
    ad = client.post("/candidates/score", json={**base, "tensor_backend": "autodiff"})
    assert ad.status_code == 200
    assert ad.json()["effective_ftl_ratio"] == pytest.approx(num["effective_ftl_ratio"], rel=1e-6)
    unsupported = {"family": "dynamic_pulse", "tensor_backend": "autodiff", **SMALL_GRID}
    bad = client.post("/candidates/score", json=unsupported)
    assert bad.status_code == 422


def test_unknown_tensor_backend_is_a_422(client):
    assert client.post("/runs", json={"n": 3, "tensor_backend": "fortran"}).status_code == 422


# --- evolve restarts through the API ------------------------------------------------------------------------


def test_evolve_run_with_restarts_completes_records_them_and_warns_when_short(client):
    r = client.post(
        "/runs",
        json={"n": 12, "families": ["alcubierre_benchmark", "dynamic_pulse"], "sampler": "evolve",
              "population": 3, "restarts": 2, "grid_mode": "importance", **SMALL_GRID},
    )  # fmt: skip
    assert r.status_code == 200
    assert any("restarts of ~6 evaluations" in w for w in r.json()["warnings"])
    polled = client.get(f"/runs/{r.json()['id']}").json()
    assert polled["status"] == "completed" and polled["config"]["restarts"] == 2
    assert polled["warnings"] == r.json()["warnings"]  # derived from the stored config on later polls too


def test_restarts_that_cannot_be_honored_are_422(client):
    base = {"families": ["alcubierre_benchmark"], **SMALL_GRID}
    wrong_mode = client.post("/runs", json={"n": 6, "sampler": "random", "restarts": 2, **base})
    assert wrong_mode.status_code == 422
    over_split = {"n": 10, "sampler": "evolve", "restarts": 3, **base}
    too_many = client.post("/runs", json=over_split)
    assert too_many.status_code == 422 and "fewer than the population" in too_many.json()["detail"]
    assert client.post("/runs", json={"n": 10, "sampler": "evolve", "restarts": 0, **base}).status_code == 422
    over_limit = {"n": 10, "sampler": "evolve", "restarts": 33, **base}
    assert client.post("/runs", json=over_limit).status_code == 422


def test_runs_without_restarts_have_no_restart_warning(client):
    r = client.post("/runs", json={"n": 4, "families": ["alcubierre_benchmark"], **SMALL_GRID})
    assert r.status_code == 200 and not any("restarts" in w for w in r.json()["warnings"])


# --- GET /runs/{id}/rescore ---------------------------------------------------------------------------------


def _launch(client, **extra):
    body = {"n": 6, "families": ["alcubierre_benchmark", "dynamic_pulse"], "seed": 4, **SMALL_GRID, **extra}
    r = client.post("/runs", json=body)
    assert r.status_code == 200
    return r.json()["id"]


def test_rescore_endpoint_validates_on_the_runs_own_box_and_flags_a_uniform_run(client):
    run_id = _launch(client)  # uniform grid
    r = client.get(f"/runs/{run_id}/rescore", params={"top": 3, "points": 32})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["run_id"] == run_id and data["validation_points"] == 32
    assert data["validation_half_extent"] == SMALL_GRID["grid_extent"]
    assert data["selection_grid"]["kind"] == "uniform" and "mixes grid differences" in data["note"]
    assert len(data["results"]) == 3 and data["pick"] == data["results"][0]["candidate_id"]
    for row in data["results"]:
        assert row["drop"] == pytest.approx(row["selection_fitness"] - row["rescored_fitness"])
    scores = [x["rescored_fitness"] for x in data["results"]]
    assert scores == sorted(scores, reverse=True)


def test_rescore_endpoint_has_no_note_for_an_importance_run(client):
    run_id = _launch(client, grid_mode="importance")
    data = client.get(f"/runs/{run_id}/rescore", params={"top": 2, "points": 32}).json()
    assert data["note"] is None and data["selection_grid"]["kind"] == "importance"


def test_rescore_endpoint_errors(client, test_engine):
    from sqlmodel import Session

    from warp_lab.db.repositories import create_run

    assert client.get("/runs/987654/rescore").status_code == 404
    assert client.get("/runs/1/rescore", params={"top": 0}).status_code == 422
    assert client.get("/runs/1/rescore", params={"points": 4}).status_code == 422
    assert client.get("/runs/1/rescore", params={"top": 26}).status_code == 422
    with Session(test_engine) as session:  # an existing run without candidates is a 409, not a 500
        empty_id = create_run(session, name="empty", search_mode="random", config={}).id
    assert client.get(f"/runs/{empty_id}/rescore").status_code == 409


# --- sparse LHS -------------------------------------------------------------------------------------------


def test_run_with_sparse_lhs_stores_the_flag_and_shows_what_it_buys(client):
    r = client.post(
        "/runs",
        json={"n": 6, "sampler": "lhs", "sparse": True, "families": ["proper_distance_shortcut"], "seed": 2,
              **SMALL_GRID},
    )  # fmt: skip
    assert r.status_code == 200, r.text
    run = client.get(f"/runs/{r.json()['id']}").json()
    assert run["status"] == "completed" and run["config"]["sparse"] is True
    assert any("sparse LHS" in w for w in run["warnings"])
    body = {"n": 4, "sampler": "lhs", "families": ["proper_distance_shortcut"], **SMALL_GRID}
    plain = client.post("/runs", json=body)
    assert client.get(f"/runs/{plain.json()['id']}").json()["config"]["sparse"] is False  # default is off


def test_run_rejects_sparse_for_other_samplers(client):
    for sampler in ("random", "evolve"):
        r = client.post("/runs", json={"n": 6, "sampler": sampler, "sparse": True, **SMALL_GRID})
        assert r.status_code == 422 and "only to the lhs" in r.json()["detail"]


# --- /candidates/score grid_mode ---------------------------------------------------------------------------


def test_score_endpoint_accepts_an_importance_grid(client):
    base = {"family": "alcubierre_benchmark", "params": ALCUBIERRE_PARAMS, **SMALL_GRID}
    uniform = client.post("/candidates/score", json=base).json()
    imp = client.post("/candidates/score", json={**base, "grid_mode": "importance"})
    assert imp.status_code == 200, imp.text
    body = imp.json()
    assert uniform["grid_points_evaluated"] == 27  # 3^3 box grid
    assert 0 < body["grid_points_evaluated"] <= 27  # 3^3 importance draws, out-of-box ones dropped
    assert body != uniform  # a different grid gives a different score
    # the FTL ratio does not depend on the grid
    assert body["effective_ftl_ratio"] == pytest.approx(ALCUBIERRE_PARAMS["v_s"], rel=1e-2)
    assert client.post("/candidates/score", json={**base, "grid_mode": "nope"}).status_code == 422
    default = client.post("/candidates/score", json=base).json()
    assert default == uniform  # omitting grid_mode is the old behavior, bit for bit


# --- importance_weighted grid mode ----------------------------------------------------------------------


def test_run_with_importance_weighted_is_marked_experimental_and_rescored_on_a_baseline_grid(client):
    r = client.post(
        "/runs",
        json={"n": 6, "sampler": "lhs", "sparse": True, "grid_mode": "importance_weighted",
              "families": ["proper_distance_shortcut"], "seed": 2, **SMALL_GRID},
    )  # fmt: skip
    assert r.status_code == 200, r.text
    run = client.get(f"/runs/{r.json()['id']}").json()
    assert run["status"] == "completed" and run["config"]["grid_mode"] == "importance_weighted"
    assert any("EXPERIMENTAL" in w for w in run["warnings"])
    data = client.get(f"/runs/{run['id']}/rescore", params={"top": 2, "points": 32}).json()
    grid = data["selection_grid"]
    assert grid["weighted_features"] is True and grid["truncate_bumps"] is True
    assert data["note"] is None and data["validation_half_extent"] == SMALL_GRID["grid_extent"]
    body = {"n": 4, "grid_mode": "importance", "families": ["alcubierre_benchmark"], **SMALL_GRID}
    plain = client.post("/runs", json=body)
    assert not any("EXPERIMENTAL" in w for w in client.get(f"/runs/{plain.json()['id']}").json()["warnings"])


def test_score_endpoint_accepts_importance_weighted(client):
    base = {"family": "alcubierre_benchmark", "params": ALCUBIERRE_PARAMS, **SMALL_GRID}
    plain = client.post("/candidates/score", json={**base, "grid_mode": "importance"})
    plus = client.post("/candidates/score", json={**base, "grid_mode": "importance_weighted"})
    assert plain.status_code == plus.status_code == 200, plus.text
    assert 0 < plus.json()["grid_points_evaluated"] <= 27
    assert plus.json()["effective_ftl_ratio"] == plain.json()["effective_ftl_ratio"]  # FTL ignores the grid


def test_sparse_lhs_defaults_to_the_promoted_importance_weighted_grid(client):
    def launch(body):
        base = {"n": 4, "families": ["dynamic_pulse"], "seed": 3, **SMALL_GRID}
        r = client.post("/runs", json={**base, **body})
        assert r.status_code == 200, r.text
        return client.get(f"/runs/{r.json()['id']}").json()

    promoted = launch({"sampler": "lhs", "sparse": True})
    assert promoted["config"]["grid_mode"] == "importance_weighted"  # the mode actually used is recorded
    assert any("default grid for sparse LHS" in w for w in promoted["warnings"])
    assert not any("is EXPERIMENTAL (promoted only" in w for w in promoted["warnings"])
    explicit = launch({"sampler": "lhs", "sparse": True, "grid_mode": "uniform"})
    assert explicit["config"]["grid_mode"] == "uniform"
    assert not any("default grid for sparse LHS" in w for w in explicit["warnings"])
    assert launch({"sampler": "lhs"})["config"]["grid_mode"] == "uniform"  # not sparse: unchanged
    assert launch({})["config"]["grid_mode"] == "uniform"  # random: unchanged
    flagged = launch({"sampler": "lhs", "grid_mode": "importance_weighted"})  # explicit but not sparse
    assert any("is EXPERIMENTAL (promoted only" in w for w in flagged["warnings"])


def test_api_runs_record_a_non_default_observer_and_ftl_term(client, monkeypatch):
    from warp_lab.config import settings

    base = {"n": 1, "families": ["modified_gravity_sandbox"], "seed": 3, **SMALL_GRID}
    plain = client.post("/runs", json=base).json()["id"]
    cfg = client.get(f"/runs/{plain}").json()["config"]
    assert "observer" not in cfg and "ftl_measure" not in cfg  # defaults are not recorded
    monkeypatch.setattr(settings, "energy_observer", "eulerian")
    monkeypatch.setattr(settings, "ftl_measure", "navigation")
    rid = client.post("/runs", json=base).json()["id"]
    cfg = client.get(f"/runs/{rid}").json()["config"]
    assert cfg["observer"] == "eulerian" and cfg["ftl_measure"] == "navigation"  # so rescore can replay them
