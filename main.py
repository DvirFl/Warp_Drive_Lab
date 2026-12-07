#!/usr/bin/env python
"""Warp Lab container entry point: the STARTUP experiment queue.

    python main.py list                      # the catalogue: what would run, on which seeds, how long (estimates)
    python main.py validate                  # seed-block and command checks (no experiment is run)
    python main.py plan [--jobs N]           # order, per-experiment estimate, total and wall-clock estimate
    python main.py status                    # what has started / finished / failed (reads the state file)
    python main.py startup [options]         # run the queue; resumable: start it again after any interruption
    python main.py run NAME                  # run a single experiment

``startup`` options: ``--only a,b``  ``--exclude c``  ``--jobs N``  ``--max-hours H``  ``--force``  ``--dry-run``
(or the environment variables WARP_LAB_AUTORUN_SELECT / _JOBS / _MAX_HOURS / _STATE; WARP_LAB_AUTORUN_DISABLE=1 makes
``startup`` a no-op).

Everything here only *produces raw results*. Each experiment replicates or extends a pre-registered one (its PREREG file is
named in the catalogue); the thresholds were fixed before the runs, and the reports grade them mechanically. Read the
PREREG file before reading a report, never change a threshold after seeing data, and treat anything not graded as
exploratory. The queue never reuses a seed block (see SPENT_SEED_BLOCKS and ``validate``).

In Docker:  docker compose --profile autorun up -d autorun   (see docs/DOCKER.md)
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "experiments" / "results"
PY = sys.executable

# =====================================================================================================================
# STARTUP SECTION 1/2: seed blocks. A seed is spent as soon as any run used it; never reuse one (HANDOFF section 0).
# =====================================================================================================================
SPENT_SEED_BLOCKS: tuple[tuple[str, int, int], ...] = (
    ("findings 1-17 and every dev/smoke seed (blocks 0-1799, listed in experiments/README.md)", 0, 1799),
    ("finding 20: candidate sampling 1800 + 1000 x family + k", 1800, 8829),
    ("finding 21: candidate sampling 9000 + 1000 x family + k", 9000, 16029),
    ("finding 22: seeds 20000-20005", 20000, 20005),
    ("finding 23: seeds 30000-30005", 30000, 30005),
)
FRESH_FROM = 40000  # every queued experiment must lie at or above this


@dataclass(frozen=True)
class Experiment:
    name: str
    title: str
    kind: str  # "replication" | "new" | "exploratory"
    prereg: str  # the pre-registration whose thresholds the report applies (none for exploratory)
    seeds: tuple[int, int]  # inclusive footprint of every seed the commands will use
    commands: tuple[tuple[str, ...], ...]  # run in order; each is resumable and must exit 0
    report: tuple[str, ...] | None  # grades the results mechanically; non-fatal if it fails
    report_file: str | None  # where the report is written (for the summary), relative to the repo root
    est_minutes: int  # rough single-core estimate from measured per-candidate costs (NOT a promise)


def _cmp(out: str, seed_start: int, seeds: int, methods: str, *extra: str) -> tuple[str, ...]:
    """`compare_search_modes.py run` at the originals' budget (400) on fresh seeds."""
    return (PY, "experiments/compare_search_modes.py", "run", "--n", "400", "--seeds", str(seeds), "--seed-start",
            str(seed_start), "--methods", methods, "--out", f"experiments/results/{out}", *extra)  # fmt: skip


def _paired(case: str, out_txt: str, *files: str) -> tuple[str, ...]:
    return (PY, "experiments/paired_replication.py", case, *[f"experiments/results/{f}" for f in files],
            "--out", f"experiments/results/{out_txt}")  # fmt: skip


def _script(name: str, *args: str) -> tuple[str, ...]:
    return (PY, f"experiments/{name}", *args)


# =====================================================================================================================
# STARTUP SECTION 2/2: the experiment catalogue, in the order the queue runs it (cheap, informative ones first).
# Seed blocks are disjoint and start at FRESH_FROM; `python main.py validate` enforces that.
# =====================================================================================================================
STARTUP_EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment(
        "f20_cost_pool", "Cost of a measured time advantage: new 240-candidate pool (replicates finding 20)",
        "replication", "PREREG_finding20.md", (41000, 41000 + 7000 + 29),
        (_script("constrained_energy_ftl.py", "run", "--seed", "41000", "--per-family", "30"),),
        _script("constrained_energy_ftl.py", "report", "--seed", "41000"),
        "experiments/results/constrained_energy_ftl_seed41000.txt", 20,
    ),
    Experiment(
        "f21_observer", "Eulerian observer re-check on 240 new candidates (replicates finding 21)",
        "replication", "PREREG_finding21.md", (50000, 50000 + 7000 + 29),
        (_script("observer_recheck.py", "run", "--seed", "50000", "--per-family", "30"),),
        _script("observer_recheck.py", "report", "--seed", "50000"),
        "experiments/results/observer_recheck_seed50000.txt", 20,
    ),
    Experiment(
        "f24_nsga2_front", "NSGA-II vs random: held-out hypervolume of the Pareto front (NEW, finding 24)",
        "new", "PREREG_finding24.md", (40700, 40711),
        (_script("pareto_compare.py", "run", "--seeds", "12", "--seed-start", "40700", "--n", "300"),),
        _script("pareto_compare.py", "report", "--seed-start", "40700"),
        "experiments/results/pareto_compare_seed40700.txt", 120,
    ),
    Experiment(
        "f16_cheap_grid", "Cheap selection grid: 27 vs 125 points, random search, 24 new seeds (replicates finding 16)",
        "replication", "PREREG_finding25.md", (40000, 40023),
        (
            _cmp("auto_f16_random_27pts_n400_seeds40000-40023.jsonl", 40000, 24, "random"),
            _cmp("auto_f16_random_125pts_n400_seeds40000-40023.jsonl", 40000, 24, "random", "--sel-points", "125"),
        ),
        _paired("r16", "auto_f16_report.txt", "auto_f16_random_27pts_n400_seeds40000-40023.jsonl",
                "auto_f16_random_125pts_n400_seeds40000-40023.jsonl"),
        "experiments/results/auto_f16_report.txt", 120,
    ),  # fmt: skip
    Experiment(
        "f13_weighted_grid", "importance_weighted for sparse LHS: 48 new seeds against the +0.02 bar (replicates finding 13)",
        "replication", "PREREG_finding25.md", (40100, 40147),
        (
            _cmp("auto_f13_lhssparse_baseline_n400_seeds40100-40147.jsonl", 40100, 48, "lhs_sparse"),
            _cmp("auto_f13_lhssparse_weighted_truncated_n400_seeds40100-40147.jsonl", 40100, 48, "lhs_sparse",
                 "--sel-weighted", "--sel-truncate"),
        ),
        _paired("r13", "auto_f13_report.txt", "auto_f13_lhssparse_baseline_n400_seeds40100-40147.jsonl",
                "auto_f13_lhssparse_weighted_truncated_n400_seeds40100-40147.jsonl"),
        "experiments/results/auto_f13_report.txt", 160,
    ),  # fmt: skip
    Experiment(
        "f17_multi_slot", "Multi-slot sparse spaces: lhs_sparse vs lhs_sparse_multi, 24 new seeds (replicates finding 17)",
        "replication", "PREREG_finding25.md", (40200, 40223),
        (_cmp("auto_f17_slots1_vs_multi_n400_seeds40200-40223.jsonl", 40200, 24, "lhs_sparse,lhs_sparse_multi"),),
        _paired("r17", "auto_f17_report.txt", "auto_f17_slots1_vs_multi_n400_seeds40200-40223.jsonl"),
        "experiments/results/auto_f17_report.txt", 75,
    ),
    Experiment(
        "f14_candidate_seed", "Per-candidate selection seed vs a fixed one, random search, 24 new seeds (replicates finding 14)",
        "replication", "PREREG_finding25.md", (40300, 40323),
        (
            _cmp("auto_f14_random_fixedseed_n400_seeds40300-40323.jsonl", 40300, 24, "random"),
            _cmp("auto_f14_random_percandseed_n400_seeds40300-40323.jsonl", 40300, 24, "random",
                 "--sel-per-candidate-seed"),
        ),
        _paired("r14", "auto_f14_report.txt", "auto_f14_random_fixedseed_n400_seeds40300-40323.jsonl",
                "auto_f14_random_percandseed_n400_seeds40300-40323.jsonl"),
        "experiments/results/auto_f14_report.txt", 75,
    ),  # fmt: skip
    Experiment(
        "f22_declared_calibration", "Findings 9-17 re-run, 12 new seeds: does the declared-FTL calibration now hold? (extends finding 22)",
        "replication", "PREREG_finding22.md", (40500, 40511),
        (_script("rerun_findings_9_17.py", "run", "--seeds", "12", "--seed-start", "40500", "--n", "200"),),
        _script("rerun_findings_9_17.py", "report", "--seed-start", "40500"),
        "experiments/results/rerun_findings_9_17_seed40500.txt", 120,
    ),
    Experiment(
        "f23_optimisers", "Optimisers on the constrained objective, 12 new seeds (replicates finding 23)",
        "replication", "PREREG_finding23.md", (40600, 40611),
        (_script("constrained_optimiser.py", "run", "--seeds", "12", "--seed-start", "40600", "--n", "300"),),
        _script("constrained_optimiser.py", "report", "--seed-start", "40600"),
        "experiments/results/constrained_optimiser_seed40600.txt", 190,
    ),
    Experiment(
        "f09_lhs_vs_random", "Sparse LHS vs random over all families, 24 new seeds (exploratory re-look at finding 9)",
        "exploratory", "PREREG_finding25.md (R9: no prediction)", (40400, 40423),
        (_cmp("auto_f09_random_vs_lhssparse_n400_seeds40400-40423.jsonl", 40400, 24, "random,lhs_sparse"),),
        _paired("r9", "auto_f09_report.txt", "auto_f09_random_vs_lhssparse_n400_seeds40400-40423.jsonl"),
        "experiments/results/auto_f09_report.txt", 75,
    ),
)


# =====================================================================================================================
# Validation
# =====================================================================================================================
def validate(experiments: Sequence[Experiment] = STARTUP_EXPERIMENTS, root: Path = ROOT) -> list[str]:
    """Problems with the catalogue: seed reuse, duplicate names, missing scripts or pre-registrations."""
    problems: list[str] = []
    names = [e.name for e in experiments]
    problems += [f"duplicate name {n!r}" for n in sorted({n for n in names if names.count(n) > 1})]
    for e in experiments:
        lo, hi = e.seeds
        if lo > hi:
            problems.append(f"{e.name}: empty seed range {e.seeds}")
        if lo < FRESH_FROM:
            problems.append(f"{e.name}: seeds start at {lo}, below the fresh range {FRESH_FROM}")
        for label, slo, shi in SPENT_SEED_BLOCKS:
            if lo <= shi and slo <= hi:
                problems.append(f"{e.name}: seeds {lo}-{hi} overlap the spent block {slo}-{shi} ({label})")
        for argv in (*e.commands, *([e.report] if e.report else [])):
            script = next((a for a in argv if a.endswith(".py")), None)
            if script and not (root / script).exists():
                problems.append(f"{e.name}: missing script {script}")
        prereg = e.prereg.split(" ")[0]
        if prereg.endswith(".md") and not (root / "experiments" / prereg).exists():
            problems.append(f"{e.name}: missing pre-registration experiments/{prereg}")
    for i, a in enumerate(experiments):
        for b in experiments[i + 1 :]:
            if a.seeds[0] <= b.seeds[1] and b.seeds[0] <= a.seeds[1]:
                problems.append(f"{a.name} and {b.name} share seeds ({a.seeds} vs {b.seeds})")
    return problems


def select(experiments: Sequence[Experiment], only: str = "all", exclude: str = "") -> list[Experiment]:
    wanted = {x.strip() for x in only.split(",") if x.strip()} - {"all"}
    skip = {x.strip() for x in exclude.split(",") if x.strip()}
    known = {e.name for e in experiments}
    unknown = (wanted | skip) - known
    if unknown:
        raise SystemExit(f"unknown experiment(s): {', '.join(sorted(unknown))}; known: {', '.join(sorted(known))}")
    return [e for e in experiments if (not wanted or e.name in wanted) and e.name not in skip]


def wall_estimate(minutes: Sequence[int], jobs: int) -> int:
    """Greedy longest-first schedule of the estimates on ``jobs`` workers (minutes)."""
    loads = [0] * max(1, jobs)
    for m in sorted(minutes, reverse=True):
        loads[loads.index(min(loads))] += m
    return max(loads)


# =====================================================================================================================
# The runner: resumable, logged, budgeted, signal-aware
# =====================================================================================================================
def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


GRADED = ("SUPPORTED", "REFUTED", "INCOMPLETE", "NOT TESTABLE")


@dataclass
class Runner:
    experiments: list[Experiment]
    state_path: Path = RESULTS / "autorun_state.json"
    logs_dir: Path = RESULTS / "autorun_logs"
    summary_path: Path = RESULTS / "AUTORUN_SUMMARY.md"
    root: Path = ROOT
    jobs: int = 1
    max_seconds: float = 0.0  # 0 = no budget
    force: bool = False
    poll: float = 0.25
    clock: Callable[[], float] = time.time
    stop_reason: str = ""
    _stop: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _children: set = field(default_factory=set)
    _deadline: float = 0.0

    # ---- state -------------------------------------------------------------------------------------------------
    def load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"version": 1, "experiments": {}}

    def _update(self, name: str, **fields) -> None:
        with self._lock:
            state = self.load_state()
            entry = state["experiments"].setdefault(name, {"status": "pending", "attempts": 0})
            entry.update(fields)
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2))
            os.replace(tmp, self.state_path)

    def todo(self) -> list[Experiment]:
        done = {n for n, v in self.load_state()["experiments"].items() if v.get("status") == "completed"}
        return [e for e in self.experiments if self.force or e.name not in done]

    # ---- control -----------------------------------------------------------------------------------------------
    def request_stop(self, reason: str) -> None:
        if not self._stop.is_set():
            self.stop_reason = reason
            self._stop.set()

    def _should_stop(self) -> bool:
        if self.max_seconds and self.clock() >= self._deadline:
            self.request_stop("time budget reached")
        return self._stop.is_set()

    def _run_command(self, argv: Sequence[str], log) -> int | None:
        """Run one command; ``None`` means it was stopped (signal or budget) before finishing."""
        log.write(f"\n$ {' '.join(argv)}\n")
        log.flush()
        # the queued experiments define their own scoring context; a user's WARP_LAB_FTL_MEASURE / ENERGY_OBSERVER must
        # not leak in (the findings 9-17 comparisons are only meaningful under the declared fitness: finding 22)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "WARP_LAB_FTL_MEASURE": "declared", "WARP_LAB_ENERGY_OBSERVER": "static"}
        proc = subprocess.Popen(list(argv), cwd=self.root, stdout=log, stderr=subprocess.STDOUT, env=env)
        with self._lock:
            self._children.add(proc)
        try:
            while proc.poll() is None:
                if self._should_stop():
                    proc.terminate()
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    return None
                time.sleep(self.poll)
            return proc.returncode
        finally:
            with self._lock:
                self._children.discard(proc)

    # ---- one experiment -----------------------------------------------------------------------------------------
    def run_experiment(self, exp: Experiment) -> str:
        if self._should_stop():
            return "skipped"
        prior = self.load_state()["experiments"].get(exp.name, {})
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        started = self.clock()
        self._update(exp.name, status="running", started=_now(), attempts=prior.get("attempts", 0) + 1, returncode=None)
        status: str = "completed"
        returncode: int | None = 0
        report_ok: bool | None = None
        with open(self.logs_dir / f"{exp.name}.log", "a") as log:
            log.write(f"\n===== {_now()}  {exp.name}: {exp.title}\n")
            for argv in exp.commands:
                rc = self._run_command(argv, log)
                if rc is None:
                    status, returncode = "interrupted", None
                    break
                if rc != 0:
                    status, returncode = "failed", rc
                    break
            if status == "completed" and exp.report:
                report_ok = self._run_command(exp.report, log) == 0
        self._update(exp.name, status=status, finished=_now(), returncode=returncode,
                     seconds=round(self.clock() - started, 1), report_ok=report_ok)  # fmt: skip
        if status == "completed":
            self._append_summary(exp, report_ok)
        return status

    def _append_summary(self, exp: Experiment, report_ok: bool | None) -> None:
        graded: list[str] = []
        if exp.report_file and (self.root / exp.report_file).exists():
            text = (self.root / exp.report_file).read_text()
            graded = [ln.strip() for ln in text.splitlines() if any(g in ln for g in GRADED)]
        with self._lock:
            new = not self.summary_path.exists()
            self.summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.summary_path, "a") as fh:
                if new:
                    fh.write("# Autorun summary\n\nRaw results come from `main.py`. Each section replicates or extends a pre-registered experiment; "
                             "the lines below are the mechanical grades of thresholds fixed BEFORE the runs. Read the PREREG file first; "
                             "anything not graded is exploratory; do not change a threshold after seeing data.\n")
                fh.write(f"\n## {exp.name}: {exp.title}\n- finished {_now()}; kind: {exp.kind}; pre-registration: `{exp.prereg}`; "
                         f"seeds {exp.seeds[0]}-{exp.seeds[1]}\n- report: `{exp.report_file}`"
                         f"{'' if report_ok in (None, True) else ' (the report command FAILED: see the log)'}\n")
                fh.writelines(f"  - {ln}\n" for ln in graded[:12])

    # ---- the queue -----------------------------------------------------------------------------------------------
    def run_all(self) -> int:
        """Run what is pending; exit code 0 (done or budget reached), 1 (a failure), 143 (stopped by a signal)."""
        queue = self.todo()
        self._deadline = self.clock() + self.max_seconds if self.max_seconds else 0.0
        results: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=max(1, self.jobs)) as pool:
            futures = {e.name: pool.submit(self.run_experiment, e) for e in queue}
            for name, fut in futures.items():
                results[name] = fut.result()
        for name, status in results.items():
            print(f"{name:28s} {status}", flush=True)
        if self.stop_reason and self.stop_reason != "time budget reached":
            return 143
        return 1 if "failed" in results.values() else 0


# =====================================================================================================================
# Command line
# =====================================================================================================================
def _print_catalogue(experiments: Sequence[Experiment], jobs: int = 1) -> None:
    print(f"{'#':>2} {'name':26s} {'kind':12s} {'seeds':13s} {'est min':>7s}  title")
    for i, e in enumerate(experiments, 1):
        print(f"{i:>2} {e.name:26s} {e.kind:12s} {f'{e.seeds[0]}-{e.seeds[1]}':13s} {e.est_minutes:>7d}  {e.title}")
    total = sum(e.est_minutes for e in experiments)
    print(f"\ntotal estimate {total} min single-core ({total / 60:.1f} h); on {jobs} job(s) about "
          f"{wall_estimate([e.est_minutes for e in experiments], jobs)} min wall "
          "(estimates from measured per-candidate costs on one core, not promises)")  # fmt: skip


def cmd_status(runner: Runner) -> int:
    state = runner.load_state()["experiments"]
    print(f"{'name':28s} {'status':12s} {'attempts':>8s} {'minutes':>8s}  finished")
    for e in runner.experiments:
        v = state.get(e.name, {})
        sec = v.get("seconds")
        minutes = "" if sec is None else f"{sec / 60:8.1f}"
        print(f"{e.name:28s} {v.get('status', 'pending'):12s} {v.get('attempts', 0):>8d} {minutes:>8s}  {v.get('finished', '')}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("list", "validate", "status", "plan", "startup", "run"):
        p = sub.add_parser(name)
        if name == "run":
            p.add_argument("name")
        if name in ("list", "plan", "startup", "status"):
            p.add_argument("--only", default=os.environ.get("WARP_LAB_AUTORUN_SELECT", "all"))
            p.add_argument("--exclude", default="")
        if name in ("plan", "startup"):
            p.add_argument("--jobs", type=int, default=int(os.environ.get("WARP_LAB_AUTORUN_JOBS", "1")))
        if name == "startup":
            p.add_argument("--max-hours", type=float, default=float(os.environ.get("WARP_LAB_AUTORUN_MAX_HOURS", "0")))
            p.add_argument("--force", action="store_true", help="re-run experiments already marked completed")
            p.add_argument("--dry-run", action="store_true")
        if name == "run":
            p.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    problems = validate()
    if a.cmd == "validate":
        ok = f"catalogue OK: {len(STARTUP_EXPERIMENTS)} experiments, disjoint fresh seed blocks from {FRESH_FROM}"
        print("\n".join(problems) if problems else ok)
        return 1 if problems else 0
    if problems:
        print("catalogue problems (nothing was run):\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    state_path = Path(os.environ.get("WARP_LAB_AUTORUN_STATE", RESULTS / "autorun_state.json"))
    chosen = select(STARTUP_EXPERIMENTS, a.name) if a.cmd == "run" else select(STARTUP_EXPERIMENTS, a.only, a.exclude)
    base = state_path.parent  # logs and the summary live next to the state file (default: experiments/results)
    runner = Runner(chosen, state_path=state_path, logs_dir=base / "autorun_logs", summary_path=base / "AUTORUN_SUMMARY.md",
                    force=getattr(a, "force", False), jobs=getattr(a, "jobs", 1))  # fmt: skip
    if a.cmd == "list":
        _print_catalogue(chosen)
        return 0
    if a.cmd == "plan":
        _print_catalogue(runner.todo(), a.jobs)
        return 0
    if a.cmd == "status":
        return cmd_status(runner)
    if os.environ.get("WARP_LAB_AUTORUN_DISABLE") == "1":
        print("WARP_LAB_AUTORUN_DISABLE=1: nothing to do")
        return 0
    runner.max_seconds = getattr(a, "max_hours", 0.0) * 3600.0
    pending = runner.todo()
    budget = f", budget {a.max_hours} h" if runner.max_seconds else ""
    print(f"[{_now()}] startup queue: {len(pending)} of {len(chosen)} experiment(s) pending, {runner.jobs} job(s){budget}; "
          f"state {state_path}", flush=True)  # fmt: skip
    if getattr(a, "dry_run", False):
        _print_catalogue(pending, runner.jobs)
        return 0
    signal.signal(signal.SIGTERM, lambda *_: runner.request_stop("SIGTERM"))
    signal.signal(signal.SIGINT, lambda *_: runner.request_stop("SIGINT"))
    code = runner.run_all()
    why = f" ({runner.stop_reason})" if runner.stop_reason else ""
    print(f"[{_now()}] queue finished with exit code {code}{why}; summary: {runner.summary_path}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
