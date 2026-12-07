# Pre-registration and outcomes for finding 20: energy cost of a *measured* time advance (HANDOFF section 7, P0 item 2)

Written before `src/warp_lab/search/constrained.py` or `experiments/constrained_energy_ftl.py` existed and before any candidate was scored with the
navigation measure. State of the world when this was written: finding 19 gives a measured FTL ratio (`ftl_measure="navigation"`, opt-in); the searches and
fitness are unchanged; nothing below has been run. Thresholds are my guesses, not fitted values.

## 0. Question and scope

Item 2 asks for "minimise physical energy subject to measured FTL >= 1 + eps" and for generators that can reach it. This round does the part that can be
done honestly without a new optimiser: define the constrained objective, then measure on a fresh random pool of every family (a) which families can
reach a measured time advance at all, (b) what the cheapest feasible candidate costs in joules, (c) whether the measured advantage is consistent with
Olum / Gao-Wald (a time advance needs NEC violation; HANDOFF P1 item 5). **Not done and not claimed:** no optimiser was run on the constrained objective
(finding 17 found no gain from evolution; a pool-and-select design is used instead), no new generator family was added, no search was re-run, findings 1-18
are untouched.

## 1. Definitions fixed before the run

* **Measured ratio** `r`: `ftl_measure="navigation"` at the scoring probe (A = origin, B = 20 along `characteristic_direction`), `NavigationConfig(spacing=0.5,
  pad=3, half_width=3)` for the pool, `spacing=0.25` (same tube) for the verification stage. Lattice paths are confined to the tube, so a path outside it is
  not used (the tube can only remove paths, the frozen-coefficient scheme is optimistic at O(h); finding 19).
* **Feasible at eps**: valid candidate and `r >= 1 + eps`. **Violation** `max(0, 1 + eps - r)`.
* **Energy**: `Score.eulerian_negative_energy_integral` `I` (dimensionless, bubble length scale 1), `E = I * L * c^4/G`, `L = 1 m`, budget 620 EJ (`I <= 5.1e-24`).
  Caveats of `energy_scale.py` apply (naive Eulerian total, foliation-dependent; no quantum inequalities).
* **Ranking rule** (Deb's feasibility rules; parameter-free): feasible before infeasible; feasible by lower `I`; infeasible by smaller violation then lower `I`;
  invalid last. A **penalty** fitness `-(log10 max(I, 1e-30) + mu * violation)` is provided for plugging into a scalar optimiser; `mu` is arbitrary and is
  not used for any claim here.
* **Pool.** 8 families (all but `minkowski`), 30 candidates each, `sample_candidate(family, default_rng(1800 + 1000 * family_index + k))` (seeds >= 1800,
  fresh). Stage 1: `ImportanceGridSpec(half_extent=3, n_points=125, seed=0)`, numeric backend, navigation measure on. Stage 2: every candidate with stage-1
  `r >= 1.001` is re-scored on the held-out grid `ImportanceGridSpec(half_extent=3, n_points=256, seed=12345)` with the fine lattice. All claims about
  energy and NEC use stage 2 values; thresholds on `r` use the stage-2 (fine) ratio.
* Alcubierre oracle for H7: on-axis ray `dx/dt = 1 + v f(|x - x_s0 - v t|)` (exact for the on-axis ray, finding 19), solved with `solve_ivp`.

## 2. Predictions (pre-registered; each with its refutation condition)

* **H1 (the old term missed real time advances).** At least 3 of the 7 non-Alcubierre families have at least one valid candidate with fine `r >= 1.01`.
  Refuted if fewer than 3 do.
* **H2 (Olum / Gao-Wald consistency).** Every stage-2 candidate with fine `r >= 1.01` has `nec_violation_integral > 1e-6` on the held-out grid.
  Refuted by any exception; an exception is either an evaluator or grid defect or a result that needs an independent check before being reported.
* **H3 (energy cost).** No candidate with fine `r >= 1.01` has `I <= 5.1e-24`, and the minimum `I` among them is `>= 1e-4` (at least 19 orders of magnitude above the
  620 EJ budget at 1 m). Refuted by any candidate under that bar; I would treat a hit as a bug until reproduced independently.
* **H4 (cost grows with the advantage).** Among stage-2 candidates with fine `r >= 1.001` (need n >= 10), Spearman(`r - 1`, `I`) `> 0.5`.
* **H5 (the declared velocity was not tracking the geometry).** Among valid non-Alcubierre candidates with a stage-1 measured ratio, Spearman(`declared_velocity`,
  `r - 1`) `< 0.5`. Refuted if `>= 0.5` (then the old term was a decent proxy for the bump families). (Reminder: for the bump families the declared velocity is
  `|beta(origin)|`, or 1.0 when the shift at the origin vanishes.)
* **H6 (the Alcubierre family is a valid check of the measure on new parameters).** For every valid `alcubierre_benchmark` candidate (v_s in 1.2-5, R in 0.5-3,
  sigma in 4-15), stage-1 `T_nav` is within 3% of the ODE oracle, and `r >= declared_velocity` (the bubble front carries the ray at least as fast as the ship).
  Refuted by any candidate outside 3% or with `r < declared_velocity (1 - 3%)`.
* **H7 (refinement).** For candidates with stage-1 `r >= 1.001`, `|(r_fine - 1) - (r_coarse - 1)| <= 0.25 (r_fine - 1)` for at least 80% of them.
  Refuted below 80%. (Bump widths down to 0.5 are only one lattice step wide at the coarse spacing, so I expect this to be the weakest prediction.)

Reported whatever they show (no prediction): per family the valid / reachable / `r > 1` counts; for eps in {0.01, 0.05, 0.2, 1.0} the number of feasible candidates, the
cheapest feasible one (family, `I`, joules, orders above budget) and the Pareto front of (max `r`, min `I`); the number of candidates with `r >= 1.001` and a
vanishing NEC integral; the top 10 by the old `aggregate_fitness` versus the top 10 by the feasibility rule at eps = 0.05.

## 3. What would change my mind
* H2 or H3 refuted: stop and investigate the evaluator (NEC / Eulerian density / navigation measure) before any further use; do not report as a discovery.
* H1 refuted: the bump families cannot produce a measurable advantage at this probe, so "widen the generators" needs a different mechanism than larger bumps.
* H6 refuted: the finding-19 measure does not generalise beyond the single benchmark point; revisit before any other number here is used.

## OUTCOMES (240 candidates, seeds 1800-1829 + 1000 x family index; `results/constrained_energy_ftl_seed1800.{jsonl,txt}`, post-hoc `..._posthoc_seed1800.txt`)

**Disclosure:** before the real run I ran the identical pipeline once on a 16-candidate dev block (seed 99, 2 per family) to find bugs; its numbers were
discarded and it shares no seed with the real block, but I did see that all predictions held on those 16. All 240 candidates were scoreable (0 errors, all valid).

| ID | Prediction | Outcome (graded mechanically by `constrained_energy_ftl.py report`) |
|---|---|---|
| H1 | >= 3 of 7 non-Alcubierre families reach fine r >= 1.01 | **Supported**: 6 of 7 (all but `matter_first`, which never leaves r = 1.000). |
| H2 | every candidate with fine r >= 1.01 has NEC integral > 1e-6 | **Supported (95 of 95), but nearly vacuous**: see reading 1. |
| H3 | none with r >= 1.01 has I <= 5.1e-24; min I >= 1e-4 | **Supported**: min I = 3.1e-3 (`dynamic_pulse`, r = 1.020), 20.8 orders above the budget at L = 1 m. |
| H4 | Spearman(r-1, I) > 0.5 over candidates with r >= 1.001 | **Supported, marginally**: 0.532 (n = 113). I would not call this robust: 0.03 above the bar, pooled over families with very different efficiencies. |
| H5 | Spearman(declared velocity, r-1) < 0.5 (non-Alcubierre) | **Supported**: -0.241 (n = 210): the old FTL term did not track the geometric advantage for the bump families (it is `|beta(origin)|`). |
| H6 | 30 random Alcubierre candidates: T_nav within 3% of the ODE oracle and r >= 0.97 x declared | **Supported**: worst error 1.19%, none outside; parameters were random (v_s 1.2-5, R 0.5-3, sigma 4-15), not hand-picked. |
| H7 | >= 80% of flagged candidates stable under refinement (25%) | **Supported**: 111 of 113 (98%). |

**What was found (descriptive, all at L = 1 m, 620 EJ, naive Eulerian total):** feasible candidates (fine r >= 1 + eps): 95 at eps = 0.01, 46 at 0.05, 30 at 0.2, 25 at 1.0
(of 240). Cheapest feasible: eps = 0.01 `dynamic_pulse` I = 3.1e-3 (3.75e41 J, 20.8 orders above budget); eps = 0.05 and 0.2 `alcubierre_benchmark` r = 1.313, I = 0.217
(2.6e43 J, 22.6 orders); eps = 1.0 `alcubierre_benchmark` r = 3.75, I = 0.915 (1.1e44 J, 23.3 orders). The old `aggregate_fitness` top 10 contains **no** candidate feasible at
eps = 0.05, and several of them are measured *delays* (r = 0.94-0.97). The (max r, min I) Pareto front has 19 points, dominated by `dynamic_pulse` at small r and
`alcubierre_benchmark` above r = 1.3.

**Reading 1 - H2 is true here but cannot detect a bug (post-hoc).** Among candidates *without* an advantage (r < 1.001) the NEC integral exceeds 1e-6 as well: 24/24, 17/17, 13/13, 18/18,
15/15, 10/10 for six families (`matter_first`: 25/30). Random bumps nearly always violate the NEC, so "advantage implies NEC violation" cannot fail on this pool. The Olum / Gao-Wald
check (HANDOFF P1 item 5) is therefore NOT tested by this experiment; it needs candidates that satisfy the NEC and carry a shift, and the pool has none.

**Reading 2 - what the energy numbers do and do not say.** (i) They are the cheapest of a *random pool* of 30 per family at a heuristic probe direction, not an optimum: they are
upper estimates of the minimum cost, and no lower bound follows. (ii) The joules are for a bubble of 1 m with the probe distance 20 m; r is dimensionless in bubble units, so shrinking
L lowers the energy only if the probe shrinks too (the same r over a fixed physical distance needs the bubble to scale with it). For reference the cheapest candidate of each family would fit
620 EJ at L ~ 2e-23 m (Alcubierre), 1.6e-21 m (`dynamic_pulse`), 1.6e-24 m (`topology_like`), but a 20 L trip is then only 3e-23 to 3e-20 m long. (iii) The `dynamic_pulse` figure is the energy on the
`t = 0` slice only (HANDOFF P1 item 7: no time integral), the likeliest reason it is the cheapest; its largest measured r is 1.032, so it matters only for eps <= 0.03. (iv) The Eulerian total is
foliation-dependent (Barzegar et al.) and no quantum inequality is applied.

**Not tested here:** an optimiser on the constrained objective, a probe-direction search, a new generator able to exceed the Alcubierre family's cost, larger pools, the time-integrated energy,
and the NEC-consistency detector (reading 1). The searches and fitness are unchanged; findings 1-19 are untouched.
