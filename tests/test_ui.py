"""Required test 8 (adapted — 'UI/backend endpoints load without
crashing' -> we now have both a UI and an API, so this file covers the
UI and test_api.py covers the API): every Streamlit page renders with no
exceptions, both against an empty DB and a populated one, using
Streamlit's headless `AppTest` (no browser needed).

`warp_lab.db.session.engine` is a module-level singleton bound to
`settings.database_url` at import time, so the module-scoped autouse fixture
below swaps it for a temp-file engine (same pattern as test_cli.py). Every
`get_session()` call inside the Streamlit pages resolves `engine` at call time,
so the swap covers them. This keeps the suite from writing into the real
data/warp_lab.db. Each test still seeds/clears the state it needs, and pages
handle both empty and populated DB states (see components.py).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

UI_DIR = Path(__file__).parent.parent / "src" / "warp_lab" / "ui"
APP_TIMEOUT = 60


def _run(path: Path) -> AppTest:
    at = AppTest.from_file(str(path))
    at.run(timeout=APP_TIMEOUT)
    return at


@pytest.fixture(scope="module", autouse=True)
def isolated_db(tmp_path_factory):
    import warp_lab.db.session as db_session_module

    original_engine = db_session_module.engine
    tmp_dir = tmp_path_factory.mktemp("ui_test_db")
    db_session_module.engine = db_session_module.create_engine(
        f"sqlite:///{tmp_dir}/test.db", connect_args={"check_same_thread": False}
    )
    yield
    db_session_module.engine = original_engine


@pytest.fixture(scope="module")
def seeded_db():
    """A small, known set of stored candidates across several families,
    for pages that expect data (Leaderboard)."""
    from warp_lab.db.session import get_session, init_db
    from warp_lab.metrics.base import EvaluationGrid
    from warp_lab.search.random_valid import run_random_search

    init_db()
    grid = EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3)
    with get_session() as session:
        run_random_search(
            session,
            n=9,
            families=(
                "alcubierre_benchmark", "minkowski", "non_alcubierre_adm",
                "matter_first", "dynamic_pulse",
            ),  # fmt: skip
            run_name="test_ui_seed",
            grid=grid,
            seed=123,
        )
    return None


def test_home_page_loads():
    at = _run(UI_DIR / "Home.py")
    assert not at.exception


def test_explorer_page_loads_for_every_editable_family():
    from warp_lab.ui.components import EDITABLE_FAMILIES

    at = _run(UI_DIR / "pages" / "1_Explorer.py")
    assert not at.exception

    family_select = at.selectbox[0]
    for family in EDITABLE_FAMILIES:
        at.selectbox[0].set_value(family).run(timeout=APP_TIMEOUT)
        assert not at.exception, f"Explorer crashed for family={family}"
    assert family_select.options == list(EDITABLE_FAMILIES)


def test_explorer_save_button_does_not_crash():
    at = _run(UI_DIR / "pages" / "1_Explorer.py")
    save_buttons = [b for b in at.button if "Save" in (b.label or "")]
    assert save_buttons, "expected a save-to-database button"
    save_buttons[0].click().run(timeout=APP_TIMEOUT)
    assert not at.exception
    assert any("Saved as candidate id" in s.value for s in at.success)


def test_leaderboard_page_loads_on_empty_db(tmp_path, monkeypatch):
    # Point at a throwaway empty DB file for this one test so the "no
    # candidates yet" branch is genuinely exercised.
    import warp_lab.db.session as db_session_module

    monkeypatch.setattr(
        db_session_module, "engine", db_session_module.create_engine(f"sqlite:///{tmp_path}/empty.db")
    )
    db_session_module.init_db()
    at = _run(UI_DIR / "pages" / "2_Leaderboard.py")
    assert not at.exception
    assert any("No candidates stored yet" in i.value for i in at.info)


def test_leaderboard_page_loads_and_inspects_every_candidate(seeded_db):
    at = _run(UI_DIR / "pages" / "2_Leaderboard.py")
    assert not at.exception
    assert len(at.dataframe) == 1

    id_select = at.selectbox[1]
    for candidate_id in id_select.options:
        at.selectbox[1].set_value(candidate_id).run(timeout=APP_TIMEOUT)
        assert not at.exception, f"Leaderboard inspector crashed for id={candidate_id}"


def test_run_search_page_executes_a_small_run():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    assert not at.exception

    at.number_input[0].set_value(6)  # "Number of candidates"
    run_buttons = [b for b in at.button if b.label == "Run"]
    assert run_buttons
    run_buttons[0].click().run(timeout=APP_TIMEOUT)
    assert not at.exception
    assert any("complete" in s.value for s in at.success)


def _set_mode(at, label: str, grid_label: str | None = None) -> None:
    mode_box = next(b for b in at.selectbox if b.label == "Search mode")
    mode_box.select(label)
    if grid_label is not None:
        next(b for b in at.selectbox if b.label == "Grid placement").select(grid_label)


def _click_run(at) -> None:
    next(b for b in at.button if b.label == "Run").click().run(timeout=APP_TIMEOUT)


def test_run_search_page_offers_every_mode_and_grid_placement():
    from warp_lab.metrics.sampling import GridMode
    from warp_lab.search.dispatch import SearchMode

    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    modes = next(b for b in at.selectbox if b.label == "Search mode")
    grids = next(b for b in at.selectbox if b.label == "Grid placement")
    assert len(modes.options) == len(SearchMode) and len(grids.options) == len(GridMode)


def test_run_search_page_lhs_mode_skips_minkowski_and_completes():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    at.number_input[0].set_value(6)
    _set_mode(at, "Latin hypercube (evenly stratified per parameter)")
    _click_run(at)
    assert not at.exception
    assert any("complete" in s.value for s in at.success)
    assert any("minkowski" in i.value and "Skipping" in i.value for i in at.info)


def test_run_search_page_evolve_with_uniform_grid_warns_and_reports_fitness():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    at.number_input[0].set_value(6)
    _set_mode(at, "Evolutionary (mu+lambda, maximizes an aggregate score)")
    next(n for n in at.number_input if n.label.startswith("Population")).set_value(3)
    at.multiselect[0].set_value(["alcubierre_benchmark", "dynamic_pulse"])
    _click_run(at)
    assert not at.exception
    assert any("hide their exotic energy" in w.value for w in at.warning)
    assert any("Best aggregate fitness" in i.value for i in at.info)


def test_run_search_page_evolve_with_importance_grid_does_not_warn():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    at.number_input[0].set_value(4)
    _set_mode(
        at,
        "Evolutionary (mu+lambda, maximizes an aggregate score)",
        "Importance-sampled (points where the walls are)",
    )
    next(n for n in at.number_input if n.label.startswith("Population")).set_value(2)
    at.multiselect[0].set_value(["alcubierre_benchmark"])
    _click_run(at)
    assert not at.exception
    assert any("complete" in s.value for s in at.success)
    assert not any("hide their exotic energy" in w.value for w in at.warning)


def test_run_search_page_rejects_a_selection_the_mode_cannot_run():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    _set_mode(at, "Latin hypercube (evenly stratified per parameter)")
    at.multiselect[0].set_value(["minkowski"])
    _click_run(at)
    assert any("supports none" in e.value for e in at.error)


def test_run_search_page_strict_autodiff_rejects_unsupported_families_and_auto_runs(no_pulse_twin):
    pytest.importorskip("jax")
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    tensor = next(b for b in at.selectbox if b.label == "Tensor engine")
    tensor.select("JAX autodiff, strict (rejects candidates without a twin)")
    at.multiselect[0].set_value(["dynamic_pulse"])
    _click_run(at)
    assert any("no JAX twin" in e.value for e in at.error)

    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    at.number_input[0].set_value(3)
    next(b for b in at.selectbox if b.label == "Tensor engine").select(
        "Auto (JAX exact derivatives where a twin exists)"
    )
    at.multiselect[0].set_value(["alcubierre_benchmark", "dynamic_pulse"])
    _click_run(at)
    assert not at.exception and any("complete" in s.value for s in at.success)


def test_run_search_page_restarts_run_and_warn_when_short():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    at.number_input[0].set_value(8)
    _set_mode(at, "Evolutionary (mu+lambda, maximizes an aggregate score)")
    next(n for n in at.number_input if n.label.startswith("Population")).set_value(3)
    next(n for n in at.number_input if n.label.startswith("Restarts")).set_value(2)
    at.multiselect[0].set_value(["alcubierre_benchmark"])
    _click_run(at)
    assert not at.exception and any("complete" in s.value for s in at.success)
    assert any("restarts of ~4 evaluations" in w.value for w in at.warning)


def test_run_search_page_rejects_restarts_for_other_modes():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    next(n for n in at.number_input if n.label.startswith("Restarts")).set_value(2)
    _click_run(at)  # default mode is random
    assert any("only to the evolve" in e.value for e in at.error)


def test_alcubierre_benchmark_page_loads():
    at = _run(UI_DIR / "pages" / "4_Alcubierre_Benchmark.py")
    assert not at.exception


def test_explorer_offers_grid_placement_and_engine_and_scores_on_an_importance_grid():
    from warp_lab.metrics.sampling import GridMode
    from warp_lab.tensors.backend import TensorBackend

    at = _run(UI_DIR / "pages" / "1_Explorer.py")
    grids = next(b for b in at.selectbox if b.label == "Grid placement")
    engines = next(b for b in at.selectbox if b.label == "Tensor engine")
    assert len(grids.options) == len(GridMode) and len(engines.options) == len(TensorBackend)
    assert not any("noisy" in c.value for c in at.caption)  # uniform default: no importance caveat
    grids.select(next(o for o in grids.options if o.startswith("Importance")))
    at.run(timeout=APP_TIMEOUT)
    assert not at.exception
    assert any("27 is noisy" in c.value for c in at.caption)  # finding-11 caveat at the default 3^3
    assert at.metric  # the score still renders


def test_explorer_strict_autodiff_for_a_family_without_a_twin_is_an_error_not_a_crash(no_pulse_twin):
    pytest.importorskip("jax")
    at = _run(UI_DIR / "pages" / "1_Explorer.py")
    at.selectbox[0].set_value("dynamic_pulse").run(timeout=APP_TIMEOUT)
    next(b for b in at.selectbox if b.label == "Tensor engine").select(
        "JAX autodiff, strict (rejects candidates without a twin)"
    )
    at.run(timeout=APP_TIMEOUT)
    assert not at.exception and any("twin" in e.value for e in at.error)


def test_run_search_page_rescores_the_best_candidates_and_flags_the_uniform_grid():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    at.number_input[0].set_value(6)
    rescore = next(n for n in at.number_input if n.label.startswith("Re-score the K best"))
    rescore.set_value(2)
    at.multiselect[0].set_value(["alcubierre_benchmark", "dynamic_pulse"])
    _click_run(at)
    assert not at.exception
    assert any("complete" in s.value for s in at.success)
    assert len(at.dataframe) == 1 and list(at.dataframe[0].value.columns)[-1] == "drop"
    assert any("Best after re-scoring" in i.value for i in at.info)
    assert any("mixes grid differences" in w.value for w in at.warning)  # uniform grid: not comparable


def test_run_search_page_rescore_is_off_by_default_and_silent_for_an_importance_run():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    at.number_input[0].set_value(4)
    at.multiselect[0].set_value(["alcubierre_benchmark", "dynamic_pulse"])
    _click_run(at)
    assert not at.exception and len(at.dataframe) == 0  # default 0: no re-scoring
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    at.number_input[0].set_value(4)
    next(n for n in at.number_input if n.label.startswith("Re-score the K best")).set_value(2)
    next(b for b in at.selectbox if b.label == "Grid placement").select(
        "Importance-sampled (points where the walls are)"
    )
    at.multiselect[0].set_value(["alcubierre_benchmark", "dynamic_pulse"])
    _click_run(at)
    assert not at.exception and len(at.dataframe) == 1
    assert not any("mixes grid differences" in w.value for w in at.warning)


def test_run_search_page_sparse_lhs_runs_with_a_note_and_other_modes_reject_it():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    at.number_input[0].set_value(5)
    at.multiselect[0].set_value(["proper_distance_shortcut"])
    sparse = next(c for c in at.checkbox if c.label.startswith("Sparse bump presence"))
    sparse.check()
    _set_mode(at, "Latin hypercube (evenly stratified per parameter)")
    _click_run(at)
    assert not at.exception and any("complete" in s.value for s in at.success)
    assert any("sparse LHS" in i.value for i in at.info)

    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    next(c for c in at.checkbox if c.label.startswith("Sparse bump presence")).check()
    _click_run(at)  # default mode is random
    assert any("only to the lhs" in e.value for e in at.error)


def test_run_search_page_importance_weighted_shows_the_experimental_warning():
    at = _run(UI_DIR / "pages" / "3_Run_Search.py")
    at.number_input[0].set_value(4)
    at.multiselect[0].set_value(["alcubierre_benchmark", "dynamic_pulse"])
    next(b for b in at.selectbox if b.label == "Grid placement").select(
        "Importance-sampled, weighted + truncated (experimental)"
    )
    _click_run(at)
    assert not at.exception and any("complete" in s.value for s in at.success)
    assert any("EXPERIMENTAL" in w.value for w in at.warning)


def test_explorer_importance_weighted_scores_and_shows_the_noise_caveat():
    at = _run(UI_DIR / "pages" / "1_Explorer.py")
    next(b for b in at.selectbox if b.label == "Grid placement").select(
        "Importance-sampled, weighted + truncated (experimental)"
    )
    at.run(timeout=APP_TIMEOUT)
    assert not at.exception and at.metric
    assert any("27 is noisy" in c.value for c in at.caption)
