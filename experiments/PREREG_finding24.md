# Pre-registration and outcomes for finding 24: front quality of NSGA-II vs random sampling (HANDOFF section 6 item (0))

Written before `experiments/pareto_compare.py` existed and before any run of this block; the run is queued in `main.py` for the container. State of the world:
`SearchMode.nsga2` and `hypervolume_3d` are built and unit-tested, but NSGA-II has never been compared with random search (finding 23 compared them on the cheapest feasible energy only, where NSGA-II
was worse: median cost ratio 3.64 against random). Thresholds below are guesses; I have no strong prior on P1.

## 1. Design fixed before the run
* 12 seeds 40700-40711; methods `random` (`compare_search_modes._stream("random")`) and `nsga2` (`NSGA2Evolver`, mu = 8); 300 evaluations each; all 8 non-trivial families; selection grid importance 27 points
  (half-extent 3, seed 0), numeric backend; **measured FTL** (`use_ftl_measure("navigation", NavigationConfig(h=0.5, pad=3, half-width=3), cache=True)`).
* Objectives of a valid candidate: measured ratio `r` (maximise), Eulerian negative-energy integral `I` (minimise), NEC violation integral `N` (minimise). Maximisation coordinates for the hypervolume:
  `a = r`, `b = -log10(max(I, 1e-8))`, `c = -log10(max(N, 1e-6))`, **reference point (1.0, -3.0, -4.0)**: only candidates with a measured advantage (`r > 1`), `I < 1e3` and `N < 1e4` count.
* Per run: take the non-dominated set of the valid candidates' selection-grid objectives (at most 60 members: the 60 with the largest crowding distance, ties by lower `I`); re-score the members on the held-out grid
  (importance, 256 points, seed 12345, same measured term); the **held-out front** is the non-dominated set of their held-out objective vectors; `HV_held` is its hypervolume; `HV_sel` is the hypervolume
  of the same members' selection-grid vectors.

## 2. Predictions (pre-registered; each with its refutation condition)
* **P1 (NSGA-II is not worse).** The median `HV_held` of `nsga2` over the 12 seeds is at least the median of `random`. Refuted if lower.
* **P2 (the measure is not vacuous).** `HV_held > 0` in at least 10 of the 12 runs of each method. Refuted otherwise.
* **P3 (winner's curse on fronts).** `HV_held < HV_sel` in at least 75% of the runs with `HV_sel > 0`, for each method. Refuted otherwise.
* **P4 (the fronts are not only Alcubierre).** The share of runs whose held-out front contains at least one member with `r >= 1.01` from a family other than `alcubierre_benchmark` is at least 75% for each method. Refuted otherwise.

Reported whatever they show (no prediction): `HV_held` / `HV_sel` per run and method, front sizes, the families on the fronts, the paired per-seed difference (`nsga2` - `random`, paired by seed index although the streams differ)
with a two-sided sign test, and the extremes of each objective on each front.

## 3. What would change my mind
* P2 refuted: the reference point or transformation is wrong for this problem; fix the definition (not the data) before reading anything else.
* P1 refuted: NSGA-II at this budget and population does not produce better fronts than sampling, which is consistent with findings 17 and 23; do not recommend `--sampler nsga2` for anything but exploration.
* P3 refuted: held-out re-scoring does not shrink fronts, so the front's selection-grid objectives are not overstated at this grid size.

## OUTCOMES
(to be appended after the run)
