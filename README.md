# Warp Metric Discovery Lab

A research-grade exploratory platform for generating, validating, and
scoring spacetime metric candidates under general relativity — looking
for geometries with Alcubierre-like "effective FTL" behavior *beyond*
the Alcubierre metric itself.

**This does not claim faster-than-light travel is physically solved.**
Every metric here is a mathematical solution to "assemble a Lorentzian
4-metric and see what stress-energy Einstein's equations say it needs" —
not a proposal for something buildable. The known result this whole
pipeline reproduces (see below) is that apparent FTL arrival requires
exotic (negative-energy / energy-condition-violating) matter, exactly as
the 1994 Alcubierre paper found. Nothing here changes that.

## The goal, and where the project actually stands

**Goal:** search for spacetime geometries with Alcubierre-like apparent FTL behaviour that need a *humanly
achievable* amount of energy. **Status: not achieved, and the tooling shows how far away it is.** Verified in this
repository (details and tests in `docs/HANDOFF.md` and `experiments/README.md`, findings 17-18):

- **Energy scale.** In `G = c = 1` a bubble of length `L` costs `E = I * L * c^4 / G` (`c^4/G = 1.2e44 J/m`), `I` the
  dimensionless Eulerian negative-energy integral. The Alcubierre benchmark (`v = 2`, `R = 1`, `sigma = 8`) has
  `I = 0.893` (exact, reproduced by the pipeline to about 1%), i.e. ~1e44 J (0.6 Jupiter masses) at `L = 1 m`: **~23
  orders of magnitude above one year of world energy use** (620 EJ). Fitting that budget at 1 m needs `I <= 5e-24`.
  `warp-lab energy-scale RUN_ID --length-m 10` prints this for a run's best candidates.
- **The FTL score is not a measured FTL.** For every candidate with a timelike assumed path, `effective_ftl_ratio`
  equals the candidate's *declared* characteristic velocity (to 1e-16), and no sampled family except the Alcubierre
  benchmark ever declares a velocity above c. Search results so far therefore compare low-energy sub-luminal or
  light-speed candidates; they say nothing about the cheapest FTL. A geometry-derived travel-time measure is the
  top item of the backlog (`docs/HANDOFF.md` section 7).
- **The literature points the same way**: superluminal travel needs negative energy (Olum; Gao-Wald), generic warp
  drives violate the NEC (Santiago-Schuster-Visser), and for the flat-slice, unit-lapse class the "total negative
  energy" is not even a physical mass (Barzegar-Buchert-Vigneron, 2026). See the reading list below.

## What's implemented

**Scientific core:**
- Full ADM (3+1) metric representation, with Alcubierre as a special case
- A general smooth-basis-function metric generator (positive-definite
  spatial metric *by construction*, asymptotically flat *by construction*)
  spanning 9 candidate populations (see `metrics/generators.py`)
- A geometry validator (symmetry, Lorentzian signature, invertibility,
  positive-definiteness, asymptotic flatness, curvature safety, smoothness)
- Two independent tensor-calculus engines — numeric (finite-difference)
  and symbolic (SymPy) — cross-validated against each other to ~1e-8
  relative error
- Energy conditions (NEC/WEC/SEC/DEC) via a metric-adapted local tetrad
- Tidal-force, horizon-warning, and FTL/geodesic-shortcut evaluators
- A multi-objective scorer + behavior-descriptor extractor + novelty
  archive (quality-diversity style search)

**Interfaces:**
- **CLI** (`warp-lab ...`) — see Quickstart below
- **Streamlit UI** (`warp-lab ui`) — Explorer (live sliders -> validator
  -> score), Leaderboard, Run Search, Alcubierre Benchmark
- **FastAPI** (`warp-lab api`, docs at `/docs`) — score/save/browse
  candidates, launch+poll search runs, list families
- **SQLite storage** — candidates, scores, descriptors, runs, papers, notes

**Search & ML:**
- Search modes 1 (random) and 4 (novelty archive) — see below for what's
  still missing
- ML surrogate (`warp-lab train-surrogate`, `warp-lab prefilter-demo`):
  predicts score fields directly from cheap candidate params (no physics
  evaluation), to pre-filter a large batch before running the expensive
  finite-difference pipeline on the promising subset

**Literature comparison:**
- `warp-lab ingest-literature` / `warp-lab compare-literature`: known
  alternative warp/FTL-shortcut metrics from the literature, with
  accurate citations. Natário (2002, zero-expansion) and Van Den Broeck
  (1999, conformal neck) are fully implemented and scoreable through the
  *exact same pipeline* as generated candidates. Krasnikov (1995),
  Lentz (2021), and Bobrick-Martire (2021) are registered with accurate
  citation metadata but not implemented as scoreable metrics — see
  `ingestion/known_metrics.py` for why each one doesn't fit this
  codebase's point-local metric representation honestly.

**Explicitly deferred (v3):**
- A real numerical-relativity solver for `matter_first` candidates (their
  companion metric is flat by default; `companion_metric="weak_field"` opts into the
  first-order Newtonian-potential metric — see that module's caveats)

## Scientific validation

Rather than ask you to trust the tensor math, `validate-alcubierre`
reproduces three textbook Alcubierre results end-to-end:

```
warp-lab validate-alcubierre
```

1. **Negative energy in the bubble wall** — NEC is violated (`nec_min < 0`)
   right where `r_s ≈ radius`, and satisfied far outside it.
2. **Zero time dilation for a bubble-center rider** — a payload riding the
   bubble's center experiences proper time *exactly* equal to coordinate
   time (`ds² = -dt²` along that path), for any `v_s`. This is the actual
   mechanism behind "effective FTL": not beating light locally, ever, but
   moving spacetime itself.
3. **Horizon formation for `v_s > 1`** — the light cone tips over
   (generalized from Alcubierre 1994 / Pfenning & Ford 1997) exactly when
   the bubble goes superluminal, and stays clear when it doesn't.

The numeric tensor engine (used on every generated candidate, which has
no closed form) is cross-checked against the exact SymPy engine in
`tests/test_tensor_engine.py` — Ricci scalar and full Einstein tensor
agree to ~1e-9 absolute error on a test metric. The Natário implementation
is independently checked against its defining property (zero shift
divergence) to ~1e-8 in `tests/test_literature_metrics.py`.

## Physics background

New to the physics, or want the formulas behind a module? [`docs/PHYSICS.md`](docs/PHYSICS.md) explains each step
of the pipeline, intuition first and formulas second: the 3+1 metric, Alcubierre / Natario / Van Den Broeck, curvature,
the stress-energy each geometry demands, NEC/WEC/SEC/DEC, tidal forces and horizons, the joule conversion, and the
numerics. It ends with a table mapping every step to its module under `src/warp_lab/`.

## Architecture

```
src/warp_lab/
  units.py, config.py        geometrized units, all tolerances in one place
  metrics/
    base.py                  MetricCandidate ABC, EvaluationGrid, Minkowski
    adm.py                   ADM assembly + Cholesky spatial-metric param
    alcubierre.py             the benchmark metric
    non_alcubierre.py        the actual search space (+ dynamic pulse)
    matter_first.py          stress-energy-first candidates (T solved, g placeholder)
    literature.py            Natário + Van Den Broeck (see ingestion/)
    generators.py            random sampling, one fn per population
    registry.py              family name -> candidate class (shared by API/UI)
    descriptors.py           behavior-vector extraction for novelty search
  tensors/
    numeric.py                finite-difference Christoffel/Riemann/Ricci/Einstein
    symbolic.py               exact SymPy reference implementation
    highprecision.py          50-digit mpmath reference (validation sweeps; scales to sharp metrics)
    autodiff.py               optional JAX backend: exact derivatives, twins for every generator family
                              plus Natario/Van Den Broeck (<=8 bumps per list). pip install -e ".[jax]"
                              Pays off beyond ~60 evaluations; set JAX_COMPILATION_CACHE_DIR to skip recompiles
    backend.py                numeric | autodiff | auto selection (settings / use_backend / --backend)
  physics/
    validators.py             spec-section-8 pass/fail checks
    energy_conditions.py      NEC/WEC/SEC/DEC via local tetrad
    tidal.py, horizons.py, ftl.py
    evaluation.py             shared per-point evaluation bundle
    scoring.py                CandidateScore aggregation
  search/
    dispatch.py               one run_search(mode, ...) entry point shared by CLI, API and UI
    rescore.py                re-score a search's top-k finalists on a fresh, larger grid (warp-lab rescore)
    runner.py                 shared generate -> score -> novelty -> store loop
    random_valid.py           mode 1 (+4): random candidate stream
    latin_hypercube.py        mode 2: Latin-hypercube design per family
    evolutionary.py           mode 3: (mu+lambda) evolutionary search, aggregate_fitness objective
    novelty.py                k-NN novelty archive
  training/
    features.py                cheap params -> fixed-length feature vector
    dataset.py, surrogate.py, prefilter.py
  ingestion/
    known_metrics.py           literature registry (citations + factories)
    loader.py                  populates db.models.Paper, scores implemented ones
  db/                         SQLModel schema + repositories
  api/                        FastAPI app (main.py, routes/, schemas.py)
  ui/                         Streamlit app (Home.py, pages/, components.py)
  cli.py                      seed / validate-alcubierre / run-random / report /
                               show / ui / api / train-surrogate / prefilter-demo /
                               ingest-literature / compare-literature
```

> Search-mode comparison (random vs LHS vs evolve, with corrections to earlier claims): see [`experiments/README.md`](experiments/README.md). **Plain `--sampler random` currently beats `lhs` and `evolve` on the real objective.**
>
> Formulas and intuition behind every module: [`docs/PHYSICS.md`](docs/PHYSICS.md).
>
> Continuing this project in a new session? Start from [`docs/HANDOFF.md`](docs/HANDOFF.md): verified status, open items, and the non-obvious gotchas.

## Quickstart

```bash
pip install -e ".[ui,api,training]"
warp-lab seed
warp-lab validate-alcubierre
warp-lab run-random --n 100
warp-lab run-random --n 100 --sampler lhs   # Latin hypercube: evenly stratified in every parameter
warp-lab run-random --n 200 --sampler evolve --grid-mode importance   # (mu+lambda) search on an aggregate score
warp-lab run-random --n 400 --sampler evolve --restarts 2 --grid-mode importance   # 2 independent runs of 200 (see experiments/)
warp-lab rescore 7 --top 8 --points 256   # re-score run 7's best candidates on a fresh grid; shows how much the search overstated them
warp-lab energy-scale 7 --length-m 10     # physical joules of run 7's best candidates, orders of magnitude above 620 EJ, Pareto flag
warp-lab pareto 7 --points 64             # NSGA-II ranks of the whole run on (FTL ratio up, joules down, NEC violation down), no weighted sum
warp-lab run-random --sampler nsga2 --n 200 --grid-mode importance   # NSGA-II search; set WARP_LAB_FTL_MEASURE=navigation for a measured FTL axis
python scripts/check_environment.py       # Python / JAX / NVIDIA footprint of this machine (see 'Hardware' below)
python scripts/install_jax_gpu.py         # optional GPU stack: lean GTX 1650 SUPER set or full (plan only unless --execute)
warp-lab report --top 10 --order-by effective_ftl_ratio
warp-lab ingest-literature
warp-lab compare-literature --backend autodiff   # exact derivatives (needs the jax extra)
warp-lab compare-literature --grid-mode importance   # sample where the walls are (see metrics/sampling.py)
warp-lab report --top 5 --format json | jq '.results[].candidate.id'   # also: show, compare-literature
warp-lab train-surrogate
warp-lab prefilter-demo
warp-lab ui     # Streamlit, http://localhost:8501
warp-lab api    # FastAPI, docs at http://localhost:8000/docs
# POST /runs  {"n": 100, "sampler": "evolve", "grid_mode": "importance", "population": 8}
#   sampler: random | lhs | evolve; grid_mode: uniform | importance. lhs/evolve skip minkowski
#   (422 if you list it explicitly). GET /runs/{id} returns `warnings`, e.g. evolve + uniform grid.
```

Run tests: `pytest` (73 tests). Covers all 8 spec-required cases: the UI
suite (`test_ui.py`) uses Streamlit's headless `AppTest` to exercise
every page, and the API suite (`test_api.py`) uses FastAPI's `TestClient`
— both caught real bugs during development (a `DetachedInstanceError`
from touching an ORM object after its session closed, twice; and a
`st.page_link` API incompatibility), which is the actual point of having
them.

## Honesty notes (per design)

- **The "FTL ratio" is the declared velocity**: `evaluate_ftl` divides the reference light time by a coordinate
  travel time that defaults to `ref_time / v_char`, so the ratio equals the candidate's own characteristic velocity
  (when the assumed straight path is timelike, else 0). It is not a travel time computed from the geometry; the
  fitness's FTL term rewards declared speed (experiments/README.md, finding 18).
- **Two energy densities**: the fitness uses `energy_density_static` (observer from the eigenvectors of the
  coordinate metric matrix); `energy_density_eulerian` is the textbook slice-normal observer, matches Alcubierre's
  closed form, and is what `energy-scale` converts to joules. Rankings agree closely (Spearman 0.989) but the values
  differ by 1.5x (Alcubierre) to 0.57x (`dynamic_pulse`).
- **Coordinate-dependence**: "FTL ratio" is measured in coordinate time
  relative to the asymptotic frame — a coordinate effect, not invariant
  physics, exactly as for the original Alcubierre metric. `horizon_penalty`
  is a coordinate-light-cone heuristic, not a rigorous apparent-horizon
  finder.
- **Grid approximation**: all `*_integral` score fields are coarse Riemann
  sums (default 5³ points) over a finite box — good for *relative*
  comparison between candidates, not precise absolute physics. Increase
  `--grid-n` for more accuracy at higher cost. This matters especially for
  Van Den Broeck: its exotic-energy region can be thinner than the default
  grid resolves.
- **`matter_first` candidates** are flagged `metric_self_consistent=False`:
  their stress-energy ansatz is real and scoreable, but the companion
  metric does not solve Einstein's equations for it (no NR solver yet).
- **Four populations** (`causal_cone_engineering`, `proper_distance_shortcut`,
  `topology_like`, `modified_gravity_sandbox`) are structured samplers over
  the same general-ADM representation, not bespoke tensor classes — see
  `generators.py` docstring.
- **Natário's shape function is our own**, not the cited paper's literal
  profile — the paper's own example doesn't asymptote to flat space in
  the coordinate sense this codebase checks (see `metrics/literature.py`
  docstring for the full explanation, including a real numerical bug this
  surfaced and how it was fixed).
- **The ML surrogate is honest about what it can't predict well**: with
  the current feature set and ~100 training samples, `effective_ftl_ratio`
  and `horizon_penalty` predict at R²>0.9, but the energy-integral fields
  currently predict *worse* than the mean (negative R²) — reported as-is
  by `train-surrogate` rather than hidden.
- Known perf inefficiency: `tidal.py` recomputes the Riemann tensor rather
  than reusing `PointEvaluation`'s — fine at v1 grid sizes, flagged for
  whoever optimizes this next.

## Hardware: CPU by default; GPU is opt-in, lean or full

warp-lab runs on the CPU and needs no NVIDIA library: `pip install -e ".[jax]"` installs plain (CPU) `jax`, and without
JAX the finite-difference engine works on its own (`scripts/run_pytest_without_jax.py`). Installing a GPU stack never
switches the platform: warp-lab stays on the CPU unless you opt in with `WARP_LAB_JAX_PLATFORMS=cuda,cpu` (or your own
`JAX_PLATFORMS`). NVIDIA wheels are published for **Linux only** (native Windows/macOS are CPU-only; Windows reaches the
GPU through WSL2, which JAX marks experimental).

If you do want the GPU there are two install profiles (policy, evidence and sizes: `src/warp_lab/tensors/gpu_profiles.py`):

| profile | what pip installs | NVIDIA wheels | size* |
|---|---|---|---|
| `gtx1650s` (default for GPU installs) | `jax[cuda12-local]` + runtime, nvcc, nvjitlink, cublas, cusolver (pip adds nvrtc, cusparse) | 7 | ~1.5 GB |
| `full` (other machines) | `jax[cuda12]` or `jax[cuda13]` | 13 (CUDA 12) | ~3.1 GB |

\* latest wheels on PyPI on 2026-10-24, from `pip install --dry-run`. The lean set is for a GeForce GTX 1650 SUPER
(Turing, compute capability 7.5, 4 GB, FP64 at 1:32) and CUDA 12 (driver >= 525); it leaves out cuDNN, cuFFT, NCCL and
NVSHMEM, which this project's kernels do not use (no convolution, FFT, sparse or multi-GPU primitive appears in them).
**The lean set was derived on a machine without a GPU and has not been run on one**: after installing, run
`--gpu-smoke` (below); if it names a missing library, add that wheel or switch to `--profile full`. float64 on a
consumer GPU is slow (1/32 rate), so time your workload against the CPU before relying on it.

```bash
python scripts/install_jax_gpu.py                          # plan only: shows the lean command, checks OS/driver/GPU model
python scripts/install_jax_gpu.py --execute                # install the lean set, then run the GPU smoke test
python scripts/install_jax_gpu.py --profile full --execute             # any other machine: jax[cuda12]
python scripts/install_jax_gpu.py --profile full --cuda 13 --execute   # jax[cuda13] (driver >= 580)
pip install -e ".[gpu-gtx1650s]"                           # the same lean set as a pip extra (Linux)
export WARP_LAB_GPU_PROFILE=full                           # make `full` the default profile for the scripts
```

```bash
python scripts/check_environment.py                        # versions, JAX backend, installed NVIDIA/CUDA pip packages
python scripts/check_environment.py --strict-cpu           # exit 1 if any NVIDIA/CUDA package is installed
python scripts/check_environment.py --profile gtx1650s     # exit 1 unless the installed wheels are exactly that profile
WARP_LAB_JAX_PLATFORMS=cuda,cpu python scripts/check_environment.py --gpu-smoke   # run the project's kernels on the GPU
```

## Docker

```bash
docker compose up --build ui api      # UI http://localhost:8501, API http://localhost:8000/docs
docker compose run --rm cli warp-lab run-random --n 200 --sampler lhs --sparse
docker compose run --rm test          # the test suite
```
A queue of fresh-seed replications and new experiments runs inside the container with `docker compose --profile autorun up -d autorun`
(catalogue and options: `python main.py list`, `docs/DOCKER.md`; nothing in it has been run at full size yet).
CPU image by default; an optional GPU override and the full list of options are in `docs/DOCKER.md`. **The image has not
been built by the authors** (no Docker daemon was available): the commands it runs were tested outside Docker, and
`docs/DOCKER.md` lists what was and was not verified.

## Reading list (verified references; full table with notes in `docs/REFERENCES.md`)

- Alcubierre 1994, [gr-qc/0009013](https://arxiv.org/abs/gr-qc/0009013); Natário 2002, [gr-qc/0110086](https://arxiv.org/abs/gr-qc/0110086);
  Van Den Broeck 1999, [gr-qc/9905084](https://arxiv.org/abs/gr-qc/9905084).
- Limits: Pfenning-Ford 1997, [gr-qc/9702026](https://arxiv.org/abs/gr-qc/9702026); Olum 1998, [gr-qc/9805003](https://arxiv.org/abs/gr-qc/9805003);
  Gao-Wald 2000, [gr-qc/0007021](https://arxiv.org/abs/gr-qc/0007021); Lobo-Visser 2004, [gr-qc/0406083](https://arxiv.org/abs/gr-qc/0406083);
  Finazzi-Liberati-Barceló 2009, [0904.0141](https://arxiv.org/abs/0904.0141).
- Recent: Santiago-Schuster-Visser, [2105.03079](https://arxiv.org/abs/2105.03079); Schuster-Santiago-Visser (ADM mass), [2205.15950](https://arxiv.org/abs/2205.15950);
  Barzegar-Buchert-Vigneron 2026, [2602.16495](https://arxiv.org/abs/2602.16495).
- "Physical" warp-drive claims (disputed): Bobrick-Martire 2021, [2102.06824](https://arxiv.org/abs/2102.06824); Lentz 2021, [2006.07125](https://arxiv.org/abs/2006.07125);
  Fell-Heisenberg 2021, [2104.06488](https://arxiv.org/abs/2104.06488); Fuchs et al. 2024, [doi:10.1088/1361-6382/ad26aa](https://doi.org/10.1088/1361-6382/ad26aa).
- Tools/analysis: Warp Factory, [2404.03095](https://arxiv.org/abs/2404.03095); Rodal on Natário, [2512.19837](https://arxiv.org/abs/2512.19837).
- Benchmarks and install docs: [Energy Institute 2024 review (620 EJ, 2023)](https://dieselnet.com/news/2024/06energyreview.php);
  [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
