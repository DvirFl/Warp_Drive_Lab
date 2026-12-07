# Running in Docker

**Status: the Dockerfile and compose files have never been built by their authors** (no Docker daemon was available).
What was tested instead: every command the image runs, outside Docker (see "What was verified" at the end). Expect the
first `docker compose build` to find something; the likeliest places are the build step and file permissions on bind mounts.

## Quick start
```bash
docker compose up --build ui api        # UI http://localhost:8501, API http://localhost:8000/docs
docker compose run --rm cli warp-lab run-random --n 200 --sampler lhs --sparse --rescore-top 8
docker compose run --rm cli warp-lab report --top 10
docker compose run --rm test            # the test suite (builds the dev image)
docker compose down                     # stop; add -v to also delete the database volume
```
The API has no authentication: do not publish port 8000 to an untrusted network.

## What is where
| | |
|---|---|
| `ui` / `api` | Streamlit and uvicorn, bound to `0.0.0.0`, health-checked, restarted unless stopped; both share one database |
| `cli` (profile `tools`) | one-off commands: `docker compose run --rm cli <command>` |
| `test` (profile `tools`) | `pytest tests/ -q` in the `dev` image (adds pytest, ruff, mypy) |
| volume `warp_data` | mounted at `/app/data`: the SQLite database and artifacts. Docker fills a new, empty volume from the image on first use, so you start with the database shipped in the repository; rebuilding the image does **not** refresh the volume (`docker compose down -v` resets it) |
| `./experiments/results` | bind-mounted into `cli`, so experiment results survive the container |

The project is installed *editable* inside the image (`/app`): the code finds `data/` relative to the source tree. The
container runs as the non-root user `warp` (uid 1000); on Linux a bind-mounted `./experiments/results` must be writable by
that uid (`chmod a+w experiments/results`, or add `user: "${UID}:${GID}"` to the `cli` service).

## Running the experiments
```bash
docker compose run --rm cli python experiments/constrained_optimiser.py run --seed-start 40000 --seeds 6 --n 300
docker compose run --rm cli python experiments/constrained_optimiser.py report --seed-start 40000
```
Use fresh seeds (40000+); the committed seed blocks are already in `experiments/results`, and re-running them is a no-op.
The runs are resumable: start the same command again after an interruption. Use `docker compose run -d` or `tmux` for the
long ones. Each process uses one core; run several with different `--seed-start` values to use more.

## The startup experiment queue (`main.py`)
`main.py` holds a catalogue of **unexplored, fresh-seed experiments** (replications of findings 13, 14, 16, 17, 20-23, an
exploratory re-look at finding 9, and a new NSGA-II vs random front-quality comparison, finding 24) and runs them one after
another inside the container. It is opt-in (a compose profile), resumable, and only *produces raw results*:
```bash
docker compose run --rm cli python main.py list          # the catalogue, seeds, estimates
docker compose run --rm cli python main.py plan --jobs 4 # order and wall-clock estimate (~16 h single core, ~4.5 h on 4 jobs)
docker compose --profile autorun up -d autorun           # start, or resume after any interruption
docker compose --profile autorun logs -f autorun         # progress
docker compose run --rm cli python main.py status        # per-experiment state
```
Options (set in `.env`, or pass to `python main.py startup`): `WARP_LAB_AUTORUN_SELECT=f24_nsga2_front,f16_cheap_grid`
(or `--only`/`--exclude`), `WARP_LAB_AUTORUN_JOBS=4` (parallel experiments; each uses one core), `WARP_LAB_AUTORUN_MAX_HOURS=8`
(a budget: the running experiment is stopped cleanly and resumes on the next start), `--force` (re-run completed ones),
`WARP_LAB_AUTORUN_DISABLE=1` (no-op). Everything is written to `./experiments/results`: the raw `*.jsonl`, the graded
`*.txt` reports, `autorun_state.json`, `autorun_logs/<name>.log` and `AUTORUN_SUMMARY.md` (survives `down -v`).

How to read the results:
- Every experiment names the pre-registration its thresholds come from (`experiments/PREREG_finding*.md`). The thresholds were
  fixed before the runs and the reports grade them mechanically (`SUPPORTED` / `REFUTED` / `INCOMPLETE`). Read the
  pre-registration before the report; never change a threshold after seeing data; anything ungraded is exploratory.
- Findings 24 and 25 are pre-registered but **have never been run**; write their outcomes into the PREREG files (as the other
  findings do) only after reading the reports.
- The queue **refuses to run** if any seed block overlaps a spent one or another experiment (`python main.py validate`), and it
  pins `WARP_LAB_FTL_MEASURE=declared` and `WARP_LAB_ENERGY_OBSERVER=static` for the experiments it launches, whatever your `.env`
  says (the findings 9-17 comparisons are meaningless under the measured fitness, finding 22).
- The time estimates are rough single-core extrapolations from measured per-candidate costs, not promises.

## Configuration (environment variables, or a `.env` file next to `docker-compose.yml`)
| variable | default | meaning |
|---|---|---|
| `WARP_LAB_FTL_MEASURE` | `declared` | `navigation` makes searches report a *measured* FTL ratio (fine lattice, about 5 s per candidate; do not use it as the scalar fitness, see HANDOFF §7 item 1) |
| `WARP_LAB_ENERGY_OBSERVER` | `static` | `eulerian` for the slice-normal energy density |
| `WARP_LAB_DATABASE_URL` | the volume's `warp_lab.db` | any SQLAlchemy URL, e.g. `sqlite:////app/data/other.db` |
| `WARP_LAB_EXTRAS` | `ui,api,training,jax` | **build** argument: the pip extras to install |
| `WARP_LAB_UI_PORT`, `WARP_LAB_API_PORT` | `8501`, `8000` | host ports |
| `WARP_LAB_SKIP_INIT` | unset | `1` skips creating the tables at container start |

The ambient options are recorded in a run's config only when non-default, and `rescore` / `warp-lab pareto` replay them
(runs made through the API record them too).

## GPU (optional, never run on a GPU)
Needs a Linux host with an NVIDIA driver and the NVIDIA container toolkit. The lean profile installs only the CUDA 12
libraries the project needs on a GeForce GTX 1650 SUPER; use `WARP_LAB_EXTRAS=ui,api,training,gpu-full` on other cards.
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm cli python scripts/check_environment.py --gpu-smoke
```
The smoke test is the arbiter: if it names a missing library, add that wheel or switch to `gpu-full`. float64 is slow on
consumer GPUs (1/32 rate), so time your workload against the CPU first.

## What was verified (outside Docker, on the same commands)
- The requirements generated for the default extras resolve with `pip` (65 packages, no NVIDIA ones); an unknown extra is an error.
- The entrypoint, run exactly as the containers would, with the compose commands for the API and the Streamlit UI on a
  temporary database: `/health` and `/_stcore/health` answered, a `POST /runs` with `sampler=nsga2` completed, `warp-lab
  pareto` ranked it, and the shipped database was untouched.
- A startup race found by that test and fixed: the UI and API containers initialise the shared database at the same time and
  SQLAlchemy's `create_all` can fail with "table already exists". Measured with the real `init_db`, two entrypoints forced
  to collide by a start barrier (12 trials each): the old entrypoint left at least one container failed in **9 of 12**; the
  new one (retry, up to five attempts) had **0 of 12** failures, with 9 trials needing a retry. Also tested with a fake
  `python` that fails twice, and for giving up after five attempts; `tests/test_docker.py` keeps a 3-trial regression
  test, which fails against the old entrypoint.
- A bug in the API found on the way, fixed: runs created through the API did not record a non-default energy observer or FTL
  term, so `rescore` and `warp-lab pareto` replayed them with the defaults. Reproduced end to end (API started with
  `WARP_LAB_ENERGY_OBSERVER=eulerian WARP_LAB_FTL_MEASURE=navigation`, a run created, then replayed from a separate process
  without those variables): without the fix the config was empty and the replay reported `declared` / `static`; with the
  fix the config has both and the replay reports `measured` / `eulerian`. The regression test fails without the fix.
- Static tests of the Dockerfile stages, the compose files, `.dockerignore` and the extras (`tests/test_docker.py`).

The queue (`main.py`) was tested with fake commands (completion, summary, resume, failure, time budget, parallel jobs, a failing
report), with two real scripts at tiny scale on dev seeds, and with a real `SIGTERM` sent to a running queue (exit code 143, the
child process gone, state `interrupted`). **No full-size experiment of the catalogue has been run.**

**Not verified:** `docker build` itself, the `autorun` service inside a container, the compose healthchecks inside a container, bind-mount permissions, the GPU
override, and the image size (expect on the order of a gigabyte: JAX, SciPy, scikit-learn, Streamlit).
