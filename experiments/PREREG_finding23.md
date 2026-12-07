# Pre-registration and outcomes for finding 23: optimisers on the constrained objective (HANDOFF P0 item 2, remaining part)

Written before `experiments/constrained_optimiser.py` existed and before any run of this block. State of the world: finding 20 sampled 30 random candidates per family and found the cheapest feasible
candidate at eps = 0.01 costs I = 3.1e-3 (a `dynamic_pulse`, t = 0 slice only), 0.217 at r = 1.31 and 0.915 at r >= 2 (Alcubierre-type); `search/constrained.py` exists; `search/nsga2.py` (P0-4) and
`run_evolutionary_search(fitness=...)` exist; no optimiser has been run on the constrained objective. Finding 17 found evolution no better than random on the scalar fitness. Thresholds are guesses.

## 0. Question and scope

Item 2 asked for "minimise physical energy subject to measured FTL >= 1 + eps" with an optimiser, not only a random pool. This round compares, at equal evaluation budget, random sampling with (a) `evolve`
maximising the penalty fitness of the constrained objective and (b) NSGA-II on (FTL ratio, energy, NEC violation). **Not claimed:** anything about eps other than the three evaluated, any global minimum
(these are best-found values of 300-evaluation runs), any comparison with other optimisers, or physical meaning beyond the caveats of `energy_scale.py` (naive Eulerian total, no quantum inequality, a 1 m
bubble with a 20 m probe).

## 1. Design fixed before the run

* **Scoring in every run:** measured FTL (`use_ftl_measure("navigation", NavigationConfig(h=0.5, pad=3, half-width=3), cache=True)`, the finding-20 coarse setting), selection grid importance 27 points (half-extent
  3, seed 0), numeric backend, all 8 non-trivial families, 300 evaluations, **6 seeds (30000-30005)**.
* **Methods:** `random` (`compare_search_modes._stream("random")`); `evolve_penalty` (`Evolver`, mu = 8, maximising `penalty_fitness(evaluate(score, ConstraintSpec(eps=0.01)), mu=300)`: a violation of 0.01
  costs three decades of energy); `nsga2` (`NSGA2Evolver`, mu = 8, objectives of `objective_vector`).
* **Outcome per run and eps in {0.01, 0.05, 1.0}:** among the valid candidates with selection ratio >= 1 + eps, the 10 with the lowest selection-grid Eulerian integral are re-scored on the held-out grid
  (importance, 256 points, seed 12345, same measured term); the outcome is the lowest held-out integral among them (the ratio does not depend on the grid). No feasible candidate = a failure (no outcome).
  `evolve_penalty` is tuned to eps = 0.01 only; its eps = 0.05 and 1.0 outcomes are off-target and reported as such.

## 2. Predictions (pre-registered; each with its refutation condition)

* **F1 (the constraint is reachable).** At eps = 0.01 and eps = 0.05 each method finds a feasible candidate in at least 5 of the 6 runs. Refuted otherwise.
* **F2 (optimisers beat the random pool at eps = 0.01).** The median over seeds of the held-out outcome is at most one third of `random`'s median, for `evolve_penalty` and (separately) for `nsga2`. Refuted per method
  otherwise (finding 17's null for evolution on the scalar fitness would be the reason).
* **F3 (an energy floor).** No run of any method reaches an outcome <= 1e-8 at any eps (at least 15 orders above the 620 EJ budget at 1 m). Any run below is treated as a defect until reproduced independently.
* **F4 (the large-advantage regime is not cheaper than the Alcubierre family).** At eps = 1.0 no outcome of any method is below 0.3 (finding 20: cheapest random-pool value 0.915). Refuted by any value below 0.3.

Reported whatever they show (no prediction): median / min / max outcome per method and eps; failure counts; the family of each run's best candidate; the best-found value over all runs per eps and its distance from
the budget in orders of magnitude; the final population of one `nsga2` run as a front.

## 3. What would change my mind
* F3 refuted: stop; check the Eulerian integral and the navigation ratio of that candidate independently before anything else.
* F2 refuted for both: the constrained objective does not give these optimisers anything the random pool lacks at this budget; the pool-based numbers of finding 20 stay the best estimate.
* F4 refuted: the Alcubierre-type cost estimate (0.9) was a property of the random pool, and optimisers find cheaper large-advantage candidates; the "cost of an Alcubierre-type bubble" must be re-stated.

## OUTCOMES (18 runs: 3 methods x 6 seeds 30000-30005, 300 evaluations each; `results/constrained_optimiser_seed30000.{jsonl,txt}`)

**Disclosure:** I read the raw per-run values at eps = 0.01 as the runs finished, before grading (the report was not run until all 18 were saved); none of the thresholds or definitions was changed. The workers were
killed by environment restarts several times and resumed per (method, seed); no run was recomputed or discarded. Medians below are held-out Eulerian integrals (L = 1 m, 620 EJ corresponds to 5.1e-24).

| ID | Verdict (graded mechanically) | Numbers |
|---|---|---|
| F1 | **Supported** | every method found a feasible candidate in 6 of 6 runs at eps = 0.01, 0.05 and 1.0 |
| F2 | **Refuted for both** | eps = 0.01 medians: `random` 2.46e-3, `evolve_penalty` 3.85e-3 (ratio 1.56), `nsga2` 8.98e-3 (ratio 3.64); the bar was <= 1/3 |
| F3 | **Supported** | lowest outcome over all 54 (run, eps) cells: 3.74e-4; none <= 1e-8 |
| F4 | **Refuted** | lowest eps = 1.0 outcome 0.222 (a `random` run, `alcubierre_benchmark`, r = 2.32), below the 0.3 floor |

**Reading 1 - the optimisers did not beat the random pool.** Neither `evolve_penalty` nor `nsga2` improves the median cost of a feasible candidate at equal budget; they are more variable (`evolve_penalty` at eps = 0.01: min 3.7e-4,
max 0.49; `nsga2`: max 0.22), and `evolve_penalty` produced the best-found value at eps = 0.01 and 0.05 in a single run each (`dynamic_pulse`, I = 3.7e-4 at r = 1.011 and 6.5e-3 at r = 1.050). This is finding 17's null for
evolution again, now on the constrained objective. With 6 seeds a modest advantage (say a factor of 2) would not have been detected; the claim is only that the predicted factor of 3 did not appear. `evolve_penalty`'s eps = 0.05 and
1.0 values are off-target by design (it optimised eps = 0.01).

**Reading 2 - the cost of an Alcubierre-type bubble is poorly pinned by pools.** Six random 300-draws give eps = 1.0 outcomes from 0.222 to 1.165 (median 0.615), against finding 20's 0.915 from one pool of 30: a factor of 5 between
pools. The defensible statement is "roughly 0.2-1 in the Eulerian integral, 22.6-23.3 orders above the budget at 1 m", not 0.915. No run went below 0.22.

**Reading 3 - the floor.** The cheapest feasible candidates at small eps are `dynamic_pulse` (t = 0 slice only, HANDOFF P1 item 7), 19.9 orders above the 620 EJ budget at 1 m (the same bubble would fit it at L ~ 1e-23 m, where a 20 L
probe is ~3e-22 m). The floor conclusion of finding 20 is unchanged, with the caveats of `energy_scale.py` (naive Eulerian total, no quantum inequality).

**Not tested here:** other penalty weights, budgets above 300, more seeds, a probe-direction search, time-integrated energy, and any optimiser other than these two.
