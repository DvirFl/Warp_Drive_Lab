"""main.py: the startup experiment catalogue and its resumable queue runner."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_main():
    spec = importlib.util.spec_from_file_location("warp_main", ROOT / "main.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["warp_main"] = module
    spec.loader.exec_module(module)
    return module


main = _load_main()
Experiment = main.Experiment


def exp(name, cmd, seeds=(60000, 60001), report=None, report_file=None, minutes=1):
    title = f"title {name}"
    return Experiment(name, title, "replication", "none", seeds, (tuple(cmd),), report, report_file, minutes)


def py(code: str) -> tuple[str, ...]:
    return (sys.executable, "-c", code)


# --- the real catalogue ------------------------------------------------------------------------


def test_catalogue_is_valid_with_disjoint_fresh_seed_blocks():
    assert main.validate() == []
    blocks = sorted(e.seeds for e in main.STARTUP_EXPERIMENTS)
    assert all(lo >= main.FRESH_FROM for lo, _ in blocks)
    assert all(a[1] < b[0] for a, b in zip(blocks, blocks[1:], strict=False))
    assert len(main.STARTUP_EXPERIMENTS) >= 10
    assert {e.kind for e in main.STARTUP_EXPERIMENTS} == {"replication", "new", "exploratory"}


def _footprint(argv: tuple[str, ...]) -> tuple[int, int] | None:
    def val(flag):
        return int(argv[argv.index(flag) + 1]) if flag in argv else None

    start, seeds = val("--seed-start"), val("--seeds")
    if start is not None and seeds is not None:
        return (start, start + seeds - 1)
    seed, per_family = val("--seed"), val("--per-family")
    if seed is not None and per_family is not None:  # 8 families at a stride of 1000 (findings 20 and 21)
        return (seed, seed + 7000 + per_family - 1)
    return None


def test_declared_seed_footprints_match_the_command_arguments():
    for e in main.STARTUP_EXPERIMENTS:
        prints = [fp for argv in e.commands if (fp := _footprint(argv))]
        assert prints, e.name
        assert (min(p[0] for p in prints), max(p[1] for p in prints)) == e.seeds, e.name


def test_every_flag_in_the_catalogue_is_accepted_by_its_script():
    helps: dict[tuple[str, str], str] = {}
    for e in main.STARTUP_EXPERIMENTS:
        for argv in (*e.commands, *([e.report] if e.report else [])):
            script = next(a for a in argv if a.endswith(".py"))
            sub = argv[argv.index(script) + 1]
            key = (script, sub if sub in ("run", "report") else "")
            if key not in helps:
                args = [sys.executable, str(ROOT / script), *([key[1]] if key[1] else []), "--help"]
                result = subprocess.run(args, capture_output=True, text=True, cwd=ROOT, timeout=120)
                assert result.returncode == 0, (key, result.stderr[-300:])
                helps[key] = result.stdout
            for flag in {a for a in argv if a.startswith("--")}:
                assert flag in helps[key], f"{e.name}: {script} {key[1]} does not accept {flag}"


def test_every_experiment_has_a_preregistration_and_a_report():
    for e in main.STARTUP_EXPERIMENTS:
        assert (ROOT / "experiments" / e.prereg.split(" ")[0]).exists(), e.name
        assert e.report is not None and e.report_file is not None, e.name
        assert e.est_minutes > 0


# --- validation, selection, estimates ----------------------------------------------------------


def test_validate_catches_seed_reuse_and_bad_entries():
    ok = exp("ok", ["true"], seeds=(60000, 60009))
    assert main.validate([ok], ROOT) == []
    def problems(*experiments):
        return main.validate(list(experiments), ROOT)

    assert any("below the fresh range" in p for p in problems(exp("a", ["true"], seeds=(39999, 40010))))
    assert any("overlap the spent block" in p for p in problems(exp("b", ["true"], seeds=(30003, 40010))))
    assert any("overlap the spent block" in p for p in problems(exp("c", ["true"], seeds=(20000, 40010))))
    assert any("share seeds" in p for p in problems(ok, exp("d", ["true"], seeds=(60005, 60020))))
    assert any("duplicate name" in p for p in problems(ok, exp("ok", ["true"], seeds=(61000, 61001))))
    assert any("missing script" in p for p in problems(exp("e", [sys.executable, "nope.py"])))
    assert any("empty seed range" in p for p in problems(exp("f", ["true"], seeds=(60010, 60000))))


def test_select_and_wall_clock_estimate():
    names = [e.name for e in main.STARTUP_EXPERIMENTS]
    assert [e.name for e in main.select(main.STARTUP_EXPERIMENTS, "all")] == names
    picked = main.select(main.STARTUP_EXPERIMENTS, "f24_nsga2_front,f20_cost_pool")
    assert [e.name for e in picked] == ["f20_cost_pool", "f24_nsga2_front"]  # catalogue order
    rest = main.select(main.STARTUP_EXPERIMENTS, "all", "f24_nsga2_front")
    assert "f24_nsga2_front" not in [e.name for e in rest]
    with pytest.raises(SystemExit, match="unknown experiment"):
        main.select(main.STARTUP_EXPERIMENTS, "nope")
    assert main.wall_estimate([120, 60, 60], 1) == 240
    assert main.wall_estimate([120, 60, 60], 2) == 120
    assert main.wall_estimate([], 4) == 0


# --- the runner (fake commands) ----------------------------------------------------------------


def runner(tmp_path, experiments, **kw):
    return main.Runner(
        experiments,
        state_path=tmp_path / "state.json",
        logs_dir=tmp_path / "logs",
        summary_path=tmp_path / "SUMMARY.md",
        root=tmp_path,
        poll=0.05,
        **kw,
    )


def test_runner_completes_logs_summarises_and_skips_completed_work(tmp_path):
    counter = tmp_path / "count"
    report = "open('rep.txt','w').write('H1: x -> SUPPORTED\\nnoise line\\nH2: y -> REFUTED (needs 3)\\n')"
    e = exp("alpha", py(f"open({str(counter)!r},'a').write('x')"), report=py(report), report_file="rep.txt")
    r = runner(tmp_path, [e])
    assert r.run_all() == 0
    state = r.load_state()["experiments"]["alpha"]
    assert state["status"] == "completed" and state["attempts"] == 1 and state["report_ok"] is True
    summary = (tmp_path / "SUMMARY.md").read_text()
    assert "alpha" in summary and "H1: x -> SUPPORTED" in summary and "REFUTED (needs 3)" in summary
    assert "noise line" not in summary and "thresholds fixed BEFORE the runs" in summary
    assert (tmp_path / "logs" / "alpha.log").exists()
    assert runner(tmp_path, [e]).run_all() == 0
    assert counter.read_text() == "x"  # the second start did not re-run it
    assert runner(tmp_path, [e], force=True).run_all() == 0 and counter.read_text() == "xx"  # --force does


def test_runner_failure_is_recorded_and_resumed_on_the_next_start(tmp_path):
    marker = tmp_path / "fixed"
    code = (
        f"import pathlib,sys\nm=pathlib.Path({str(marker)!r})\n"
        "if not m.exists():\n    m.write_text('1'); sys.exit(3)"
    )
    e = exp("flaky", py(code))
    r = runner(tmp_path, [e])
    assert r.run_all() == 1
    assert r.load_state()["experiments"]["flaky"]["status"] == "failed"
    assert r.load_state()["experiments"]["flaky"]["returncode"] == 3
    assert not (tmp_path / "SUMMARY.md").exists()  # failed runs are not summarised
    r2 = runner(tmp_path, [e])
    assert r2.run_all() == 0
    entry = r2.load_state()["experiments"]["flaky"]
    assert entry["status"] == "completed" and entry["attempts"] == 2


def test_a_failing_report_does_not_fail_the_experiment(tmp_path):
    e = exp("rep", py("pass"), report=py("raise SystemExit(1)"), report_file="missing.txt")
    r = runner(tmp_path, [e])
    assert r.run_all() == 0
    assert r.load_state()["experiments"]["rep"]["status"] == "completed"
    assert r.load_state()["experiments"]["rep"]["report_ok"] is False
    assert "report command FAILED" in (tmp_path / "SUMMARY.md").read_text()


def test_time_budget_interrupts_and_the_next_start_resumes(tmp_path):
    marker = tmp_path / "started"
    code = (
        f"import pathlib,time\nm=pathlib.Path({str(marker)!r})\n"
        "if m.exists():\n    raise SystemExit(0)\nm.write_text('1')\ntime.sleep(60)"
    )
    e = exp("slow", py(code))
    r = runner(tmp_path, [e], max_seconds=1.0)
    t0 = time.time()
    assert r.run_all() == 0  # reaching the budget is not an error
    assert time.time() - t0 < 30 and r.stop_reason == "time budget reached"
    assert r.load_state()["experiments"]["slow"]["status"] == "interrupted"
    assert runner(tmp_path, [e]).run_all() == 0
    assert runner(tmp_path, [e]).load_state()["experiments"]["slow"]["status"] == "completed"


def test_budget_stops_the_queue_without_starting_later_experiments(tmp_path):
    first = exp("first", py("import time; time.sleep(60)"), seeds=(60000, 60001))
    second = exp("second", py("pass"), seeds=(60010, 60011))
    r = runner(tmp_path, [first, second], max_seconds=1.0)
    assert r.run_all() == 0
    state = r.load_state()["experiments"]
    assert state["first"]["status"] == "interrupted" and "second" not in state


def test_a_stop_request_terminates_the_child_and_exits_143(tmp_path):
    e = exp("long", py("import time; time.sleep(60)"))
    r = runner(tmp_path, [e])
    codes: list[int] = []
    thread = threading.Thread(target=lambda: codes.append(r.run_all()))
    thread.start()
    time.sleep(1.5)
    r.request_stop("SIGTERM")
    thread.join(timeout=40)
    assert not thread.is_alive() and codes == [143]
    assert r.load_state()["experiments"]["long"]["status"] == "interrupted"


def test_jobs_run_experiments_in_parallel(tmp_path):
    a = exp("a", py("import time; time.sleep(2)"), seeds=(60000, 60001))
    b = exp("b", py("import time; time.sleep(2)"), seeds=(60010, 60011))
    t0 = time.time()
    assert runner(tmp_path, [a, b], jobs=2).run_all() == 0
    assert time.time() - t0 < 3.6  # two sequential 2 s jobs would take at least 4 s


def test_state_writes_are_atomic(tmp_path):
    r = runner(tmp_path, [exp("s", py("pass"))])
    r.run_all()
    assert not (tmp_path / "state.tmp").exists()  # the atomic replace left no temporary file behind


def test_children_run_with_the_default_scoring_context_whatever_the_user_set(tmp_path, monkeypatch):
    monkeypatch.setenv("WARP_LAB_FTL_MEASURE", "navigation")
    monkeypatch.setenv("WARP_LAB_ENERGY_OBSERVER", "eulerian")
    out_file = str(tmp_path / "env.txt")
    dump = (
        f"import os; open({out_file!r}, 'w')"
        ".write(os.environ['WARP_LAB_FTL_MEASURE'] + ',' + os.environ['WARP_LAB_ENERGY_OBSERVER'])"
    )
    assert runner(tmp_path, [exp("envcheck", py(dump))]).run_all() == 0
    assert (tmp_path / "env.txt").read_text() == "declared,static"


# --- the command line --------------------------------------------------------------------------


def run_cli(*args, env_extra=None):
    env = {**os.environ, **(env_extra or {})}
    cmd = [sys.executable, str(ROOT / "main.py"), *args]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env, timeout=120)


def test_cli_list_validate_plan_and_dry_run(tmp_path):
    state = str(tmp_path / "state.json")
    env = {"WARP_LAB_AUTORUN_STATE": state}
    assert "f24_nsga2_front" in run_cli("list").stdout
    assert run_cli("validate").returncode == 0
    plan = run_cli("plan", "--jobs", "4", env_extra=env)
    assert plan.returncode == 0 and "wall" in plan.stdout and "single-core" in plan.stdout
    dry = run_cli("startup", "--dry-run", "--only", "f24_nsga2_front", env_extra=env)
    assert dry.returncode == 0 and "1 of 1 experiment(s) pending" in dry.stdout
    assert "f24_nsga2_front" in dry.stdout
    assert not Path(state).exists()  # a dry run changes nothing
    off = run_cli("startup", env_extra={**env, "WARP_LAB_AUTORUN_DISABLE": "1"})
    assert off.returncode == 0 and "nothing to do" in off.stdout and not Path(state).exists()
    status = run_cli("status", env_extra=env)
    assert status.returncode == 0 and "pending" in status.stdout


def test_cli_rejects_unknown_experiments():
    result = run_cli("run", "no_such_experiment")
    assert result.returncode != 0 and "unknown experiment" in (result.stderr + result.stdout)


def test_logs_and_summary_follow_the_state_file_directory(tmp_path):
    state = tmp_path / "elsewhere" / "state.json"
    env = {"WARP_LAB_AUTORUN_STATE": str(state)}
    result = run_cli("startup", "--dry-run", "--only", "f24_nsga2_front", env_extra=env)
    assert result.returncode == 0  # a dry run writes nothing, but the paths are wired from the state path
    assert not (ROOT / "experiments" / "results" / "autorun_logs").exists()
