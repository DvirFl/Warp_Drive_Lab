# Experiment: do the search modes differ on the real objective?

`compare_search_modes.py` compares **random** (the production generators), **Latin hypercube** and
**evolutionary** search at equal budget on `aggregate_fitness` over every family that has a parameter
space (all but `minkowski`). The committed results in `results/` are what the numbers below come from;
`tests/test_experiments.py` pins them, so this file cannot drift from the data.

```bash
JAX_COMPILATION_CACHE_DIR=/tmp/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
  python experiments/compare_search_modes.py run --n 200 --seeds 12 --out results.jsonl
python experiments/compare_search_modes.py analyze --out results.jsonl
python experiments/compare_search_modes.py plateau a.jsonl b.jsonl --checkpoint 200 --threshold 0.47
```

It is resumable (finished `(method, seed)` pairs are skipped) and runs ~17-20 s per 200-evaluation run
with `--backend auto` and a warm JAX cache.

## Corrections to earlier findings (read this first)

Findings 1-5 below were written before the equal-budget comparison (finding 6) and the single-family test
(finding 7). Those two overturn parts of them:

* **Evolve is not better than random, and is sometimes worse.** On fresh seeds 300-323 a single evolve run
  (the first restart of the restart arm) scores **-0.068 below random at n=200** (95% CI [-0.123, -0.013],
  p=0.016); at an equal total budget of 400, 2 x 200 restarts are -0.035 below random (CI [-0.081, +0.008],
  p=0.29, not significant). "No significant difference" in finding 1 came from 12 seeds that happened to
  favor random's weak side.
* **The 0.47-0.49 level is `dynamic_pulse`'s ceiling, not the best attainable.** Random search reached >= 0.50
  in 7/24 runs at n=400 (best 0.651, mostly `proper_distance_shortcut` and `non_alcubierre_adm`); evolve and
  restarts never exceeded 0.487 and won with `dynamic_pulse` in 23/24 runs.
* **"Random and LHS never reach the plateau" was a 12-seed artifact.** Seeds 0-11: 0/12 random runs >= 0.47
  at n=200; seeds 300-323: 7/24 (Fisher p~0.07).
* **"Family collapse" is not the main problem** (finding 3 listed it as a failure mode): evolving *inside one
  family* is still far worse than random in that family (finding 7). **The parameter space was the cause**
  (finding 8): letting bumps be absent lifts Latin hypercube from 0.165 to 0.519, above random in that family.
  **Across all families the average advantage over random disappears** (finding 9: 0.437 vs 0.412, n.s.); what
  remains is lower variance and a safer worst case.

## Design (and why)

* **Importance grid for selection** (27 points, fixed seed), never the uniform grid: on a uniform grid the
  optimizer breeds candidates that hide their wall energy (see `docs/HANDOFF.md` section 4).
* **Held-out judging.** Taking the best of 200 noisy scores and reporting that same score is a winner's
  curse, so each method's best candidate at the checkpoints (n = 50 / 100 / 200) is re-scored on a *fresh,
  larger* importance grid (256 points, different seed). All comparisons use the held-out value.
* **Replicates and tests:** 12 independent seeds per method, Mann-Whitney U, and a bootstrap CI on the
  difference in means.

## Findings

**1. [Superseded by finding 6] The three methods were not distinguishable on seeds 0-11** (held-out fitness):

| budget | random | LHS | evolve | evolve - random (95% CI, p) | evolve - LHS (95% CI, p) |
|---|---|---|---|---|---|
| n=50  | 0.270 | 0.280 | 0.263 | -0.007 [-0.080, +0.058], p=0.58 | -0.017 [-0.084, +0.042], p=0.89 |
| n=100 | 0.308 | 0.305 | 0.341 | +0.033 [-0.036, +0.102], p=0.40 | +0.036 [-0.022, +0.090], p=0.11 |
| n=200 | 0.376 | 0.359 | 0.392 | +0.016 [-0.050, +0.081], p=0.51 | +0.032 [-0.025, +0.088], p=0.58 |

An earlier 3-seed comparison suggested a 6-8% edge for evolve; that was noise. Detecting the observed
gaps would need roughly 84 (vs LHS) to 480 (vs random) seeds per group, at the observed spread, so these differences are
practically small next to the run-to-run variation. LHS is the most consistent (SD 0.034 vs 0.071 random,
0.100 evolve). The winner's-curse gap (selection minus held-out mean) is small on average (<= 0.017) but
not negligible per run (largest: an evolve winner scored 0.378 on the selection grid and 0.261 held-out).

**2. [Qualified, see corrections] Evolutionary search is bimodal.** At n=200, 6 of 12 runs reach a plateau at 0.47-0.49 (higher than any
random or LHS run: maxima 0.461 and 0.413) and 6 are stuck at 0.23-0.34, with nothing in between.
The means are similar because the two groups average out. The plateau is `dynamic_pulse` with amplitude
~ -0.80 and spatial width ~ 2.95, i.e. at the *edge* of both parameter ranges (effective FTL ~0.79, no horizon).
*Caveat:* the 0.47 threshold was chosen after looking at seeds 0-11 (post-hoc Fisher p=0.014, uncorrected);
the bimodality **replicated on fresh seeds 100-111** (4/12 at the plateau, mean 0.356, SD 0.093).

**3. Why runs get stuck** (replaying five seeds; partly anecdotal): two runs show *family collapse* (the whole
population ended up in one wrong family, `non_alcubierre_adm` or `alcubierre_benchmark`: with 8 families
sharing a population of 8, whichever family is lucky early takes over); one run sits in a *sign basin*
inside `dynamic_pulse` (amplitude +0.61 instead of -0.80). The other three stuck `dynamic_pulse` runs were
not inspected.

**4. A bigger population and more budget do not fix it** (follow-up on fresh seeds 100-111, threshold fixed
beforehand):

| arm | mean | SD | min | reached >= 0.47 |
|---|---|---|---|---|
| A: mu=8, n=200 (baseline) | 0.356 | 0.093 | 0.230 | 4/12 |
| B: mu=16, n=200 | 0.372 | 0.128 | 0.035 | 3/12 (vs A: Fisher p=1.0) |
| C: mu=8, n=400 | 0.375 | 0.086 | 0.272 | 4/12 |

Doubling the budget improved all 12 runs slightly (+0.018 on average) but moved none of the stuck runs into
the plateau, so they are converged to a local optimum, not under-explored. This is structural premature
convergence, not something `--population` or `--n` repairs.

**5. Restarts rescue stuck runs; more evaluations do not** (pre-registered on fresh seeds 200+; arms D and E).
Hypotheses written down before running: *P1* at a total budget of 400, 2 restarts x 200 reach the plateau
more often than 1 run x 400 (predicted 0.6-0.7, "refuted if <= 0.45"); *P2* 4 restarts x 100 do worse than
2 x 200, because a plateau needs more than ~100 evaluations. Restarts are independent runs (own seed, fresh
Latin-hypercube population); the final pick is the best **selection** score across restarts (never held-out).

| arm | total budget | mean | SD | min | reached >= 0.47 |
|---|---|---|---|---|---|
| C: 1 run x 400 (seeds 100-111) | 400 | 0.375 | 0.086 | 0.272 | 4/12 (0.33) |
| D: 2 restarts x 200 (seeds 200-223) | 400 | 0.418 | 0.093 | 0.186 | 14/24 (0.58; 95% Wilson CI [0.39, 0.76]) |
| E: 4 restarts x 100 (seeds 200-211) | 400 | 0.433 | 0.050 | 0.314 | 3/12 (0.25) |

* **P1 is not refuted** (0.58 > 0.45, just under the predicted 0.6-0.7), **but the direct comparison with the
  single 400-evaluation run is not significant**: plateau Fisher p=0.29, mean difference +0.043 with 95% CI
  [-0.019, +0.100]. The baseline has only 12 runs; detecting a gap of the observed size (0.33 vs 0.58) at 80% power
  would take roughly 60 runs per arm.
* **The mechanism is better supported than the headline test.** Of the runs stuck at n=200, *extending* the same
  run to 400 evaluations rescued 0/8 (arm C), whereas an *independent second restart* rescued 6/16 (arm D;
  Fisher p=0.066, small n). And restarts behave like independent trials: the pooled per-run plateau rate over
  48 single n=200 runs is 0.375, which predicts 1-(1-0.375)^2 = 0.61 for best-of-2; arm D observed 0.58.
* **P2: direction as predicted, not significant** (3/12 vs 14/24, Fisher p=0.083). In the 10 single runs that
  reached the plateau, the selection score first hit 0.47 at 118-192 evaluations (median 155), and in none of
  them within 100, so 100-evaluation restarts mostly stop before the plateau is reachable. (Their *mean*
  fitness is not worse: 0.433, since best-of-4 lifts the floor.)
* **Exploratory prediction from existing runs** (`bestof` subcommand: exact best-of-k over the 24 single n=200
  runs, picking by selection score): P(plateau) = 0.42 / 0.67 / 0.82 / 0.91 for k = 1 / 2 / 3 / 4
  (budgets 200 / 400 / 600 / 800), assuming independence, which arm D supports for k=2.
* **A cost of picking by a noisy score:** in 3 of 24 arm-D runs (seeds 212, 218, 222) the final pick had
  *lower* held-out fitness than the first restart alone, and one fell from 0.338 to 0.186, below any
  single run's floor (~0.23). Restarts raise the mean and the upper tail, but selecting among stuck
  candidates reintroduces a mild winner's curse at the low end. Re-scoring finalists on a larger grid before
  picking would likely help; that is untested (candidates were not stored in these runs).

**6. Equal total budget (400), fresh seeds 300-323, 24 runs per arm.** Restarts = 2 x 200 evaluations.
*Pre-registered prediction (before running): restarts beat both random and LHS by >= 0.02 in mean held-out
fitness; refuted if restarts' mean <= the better of the two.* **Refuted** against random.

| method | mean (se) | median | reached >= 0.47 | reached >= 0.50 | best | winning family |
|---|---|---|---|---|---|---|
| random | **0.463** (0.018) | 0.454 | 11/24 | 7/24 | 0.651 | 5 families (`proper_distance_shortcut` 8) |
| 2 x 200 restarts | 0.428 (0.015) | 0.479 | 15/24 | 0/24 | 0.487 | `dynamic_pulse` 23, `alcubierre_benchmark` 1 |
| Latin hypercube | 0.385 (0.007) | 0.382 | 0/24 | 0/24 | 0.436 | `dynamic_pulse` 24 |

Restarts vs random: -0.035, 95% CI [-0.081, +0.008], Mann-Whitney p=0.29. Restarts vs LHS: +0.042, CI
[+0.009, +0.073], p=0.033 (plateau rate p<0.001). At the n=200 checkpoint (random 0.422, LHS 0.355, a single
evolve run 0.354): evolve - random -0.068, CI [-0.123, -0.013], p=0.016. Restarts have the higher *median*
and lower spread than random but a much lower ceiling: they all converge on the same family.

**7. Single-family diagnostic: proper_distance_shortcut only (n=200, seeds 400-411, 12 runs per arm).**
*Pre-registered hypothesis: if collapse onto one family were the bottleneck, evolving inside the better
family would give a median held-out fitness above 0.50 (dynamic_pulse's ceiling is 0.487), and beat random;
refuted if the median <= 0.487.* **Refuted:**

| method | mean (se) | median | reached >= 0.47 | best |
|---|---|---|---|---|
| random | **0.457** (0.040) | 0.487 | 7/12 | 0.624 |
| evolve | 0.260 (0.017) | 0.250 | 0/12 | 0.364 |
| Latin hypercube | 0.165 (0.025) | 0.153 | 0/12 | 0.330 |

Evolve - random: -0.197, 95% CI [-0.275, -0.113], p=0.001. Within a single family, the same budget and a
space-filling design (LHS) score 0.29 *below* random. That is not an optimizer problem. **Leading
explanation (tested in finding 8):** `random` draws from the production generators, which choose
how many bumps each axis has *including none*, while the LHS/evolve parameter spaces fix exactly one bump per
slot. If good candidates are sparse (unwanted bumps absent), a fixed-structure space can only approximate
them (amplitude near but never exactly 0), and 200 evaluations in a ~30-dimensional box rarely get all the
unwanted amplitudes near zero. Other differences between the generators and the spaces (copied ranges,
structure of the lapse/spatial bumps) are not ruled out.

**8. Sparse spaces: letting bumps be absent (proper_distance_shortcut only, n=200, seeds 500-511, 12 per arm).**
`sparse=True` adds one on/off presence gene per shift axis and for the lapse list. For this family
(`max_bumps_per_axis=1`) the sparse space matches the production generator's support: the 16 bump-presence
patterns differ by <= 0.011 in probability over 4000 draws, and every bump parameter's spread matches
(e.g. amplitude sd 0.289 vs 0.290). *Pre-registered: H1 sparse LHS lands within 0.05 of random and >= 0.315
(0.15 above the old-space LHS); refuted if < 0.35 or more than 0.10 from random. H2 sparse evolve beats random
and sparse LHS by >= 0.03; refuted if sparse evolve <= random.*

| method | mean (se) | median | SD | min | reached >= 0.47 |
|---|---|---|---|---|---|
| **sparse LHS** | **0.519** (0.025) | 0.533 | 0.085 | 0.320 | **10/12** |
| random | 0.396 (0.042) | 0.388 | 0.147 | 0.142 | 4/12 |
| sparse evolve | 0.365 (0.055) | 0.327 | 0.192 | 0.035 | 3/12 |
| old-space evolve | 0.246 (0.017) | 0.251 | 0.058 | 0.164 | 0/12 |

* **H1 half-confirmed:** the space explains the gap (old-space LHS 0.165 on seeds 400-411 -> sparse LHS 0.519),
  but the "within 0.05 of random" prediction is **refuted in the favorable direction**: sparse LHS is
  +0.123 above random (95% CI [+0.029, +0.215], Mann-Whitney p=0.046, plateau-rate Fisher p=0.036). With 12
  seeds and several comparisons this is suggestive, not conclusive; random also swings between seed blocks
  (0.457 on seeds 400-411, 0.396 here). Sparse LHS is also the most consistent method (SD 0.085, worst run 0.320).
* **H2 refuted:** sparse evolve (0.365) is not above random (-0.031, CI [-0.160, +0.096], p=0.47) and is
  0.155 *below* sparse LHS (CI [+0.038, +0.264] for the reverse difference; p=0.069, plateau-rate p=0.012).
  The sparse space does help evolution (+0.118 over old-space evolve, p=0.019), but a hill-climber in a
  34-dimensional space with 200 evaluations still loses to stratified sampling.
* **Scope.** One family, 12 seeds, one budget. The sparse space cannot represent bump counts above 1 per list,
  so the other non_alcubierre-based families (up to 2-3 bumps in the generators) are only partly covered; it
  changes nothing for `alcubierre_benchmark`, `dynamic_pulse` or `matter_first`. Whether sparse LHS beats
  random *across all families at an equal total budget* has not been tested.

**9. Sparse LHS vs random over all families at an equal budget (400; seeds 600-623, 24 per arm).**
*Pre-registered: sparse LHS beats random's mean by >= 0.02; refuted if it is <= random's mean. Secondary:
it reaches >= 0.50 at least as often. Known risk: one presence slot per list cannot express the 2-3 bumps
the `non_alcubierre_adm`/`causal_cone_engineering` generators allow.*

| method | mean (se) | median | SD | min | reached >= 0.47 | reached >= 0.50 | best |
|---|---|---|---|---|---|---|---|
| sparse LHS | 0.437 (0.014) | 0.438 | 0.066 | **0.334** | 9/24 | 4/24 | 0.587 |
| random | 0.412 (0.027) | 0.422 | 0.132 | **-0.072** | 7/24 | 6/24 | 0.599 |

* **The mean difference is small and not distinguishable from zero:** +0.025, 95% CI [-0.029, +0.088],
  Mann-Whitney p=0.64 (at the n=200 checkpoint +0.061, CI [-0.000, +0.127], p=0.07). The pre-registered
  point-estimate criterion (>= +0.02) is technically met, but with that interval it is **inconclusive**, and
  the secondary criterion is not met (4/24 vs 6/24 at >= 0.50).
* **Random's mean moves between seed blocks about as much as the methods differ:** 0.463 on seeds 300-323,
  0.412 here. Pooling random's two blocks (an exploratory step taken after seeing both) gives 0.437, *equal*
  to sparse LHS (0.437).
* **What is clear is the spread, not the mean.** Sparse LHS has half random's SD (0.066 vs 0.132) and a much
  safer floor (worst run 0.334 vs -0.072); random keeps a slightly better upper tail. Sparse LHS wins with
  `modified_gravity_sandbox` and `non_alcubierre_adm` (9 each), random with `proper_distance_shortcut` (8),
  `modified_gravity_sandbox` and `dynamic_pulse` (5 each).
* **Random's worst run is a grid-fooled candidate, not a scoring bug.** Seed 603's winner (`topology_like`)
  scored 0.389 on the 27-point selection grid and **-0.072** on the 256-point held-out grid: a drop of 0.46,
  three times the next-largest drop (0.157). The cheap grid missed energy the larger grid caught. Held-out
  judging is what exposed it; re-scoring finalists on a larger grid would have avoided picking it.
  **Why it missed is in finding 11** (the family's `sampling_features` are complete; it is a coarse grid whose
  error is shared across candidates through the fixed seed, and best-of-N noise is *not* the explanation).
* **Net:** the +0.123 advantage seen inside `proper_distance_shortcut` (finding 8) mostly disappears once all
  families compete; what remains is *reliability*, not a higher average. That is a different claim from "sparse
  LHS is better", and it is the only one this experiment supports.

**10. Re-scoring the top finalists on a fresh grid** (`warp-lab rescore`, `search/rescore.py`; all families, budget 400,
seeds 700-715, 16 runs per method; finalists = top 8 by selection score; re-scored on a 256-point importance grid
with seed 777; the pick is judged on the separate held-out grid, seed 12345; paired, so each run has both a plain
and a re-scored pick). *Pre-registered: P1 re-scoring raises random's mean held-out pick by >= 0.03 (refuted if
< 0.01); P2 it removes catastrophic picks; P3 the gain is smaller for sparse LHS than for random.*

| method | plain top-1 pick (mean / worst) | re-scored pick (mean / worst) | paired gain | picks changed |
|---|---|---|---|---|
| random | 0.439 / 0.296 | 0.442 / 0.363 | +0.003, CI [-0.007, +0.016], Wilcoxon p=0.66 | 2/16 |
| sparse LHS | 0.445 / 0.172 | 0.475 / 0.372 | **+0.030**, CI [+0.007, +0.060], p=0.028 | 6/16 |

* **P1 refuted** (random gains +0.003, below the 0.01 refutation line; one changed pick improved by +0.083, one got
  worse by -0.036).
* **P2 not testable here:** random produced no catastrophic pick in these 16 seeds (worst plain run 0.296), so there
  was nothing to remove; the failure in finding 9 (seed 603, 0.389 -> -0.072) did not recur.
* **P3 refuted, in the opposite direction:** re-scoring helps *sparse LHS*, not random. Six of its 16 picks changed,
  all improved (none got worse), and its worst run went from 0.172 to 0.372. Of the 8 changed picks overall, 7
  moved to the original rank-2 candidate. Where the original #1 survived, the cheap grid overstated it by only
  ~0.03-0.04 for both methods.
* **Exploratory (not pre-registered, not significant):** after re-scoring, sparse LHS 0.475 vs random 0.442 (+0.034,
  95% CI [-0.005, +0.075], p=0.15); before, 0.445 vs 0.439 (+0.007, p=0.75). Spread after re-scoring: SD 0.068 vs 0.050.
* **Scope:** 16 runs per method; the p=0.028 is one of several tests and is uncorrected, so read it as suggestive.
  Re-scoring costs 8 extra evaluations at 256 points per run (~25 s here vs ~40 s for the 400-evaluation search).

**11. Why the 27-point grid missed seed 603's energy, and an opt-in fix** (`diagnose_grid_noise.py`,
`compare_grid_variants.py`, `compare_search_modes.py paired`; all hypotheses were written down before each run, the
full text, with outcomes appended, is in `experiments/PREREG_finding11.md`).

*Replay.* Random seed 603 (n=400, all families) reproduces exactly: winner at index 143, selection 0.388857,
held-out -0.071604. The winner has no shift bumps, one weak lapse bump (amplitude 0.029) and a strong spatial-metric
contraction (width 0.95). The negative-energy and NEC terms of `aggregate_fitness` explain 0.2563 + 0.2042 = 100%
of the 0.46 drop. Negative-energy integral: 0.755 on the 27-point grid vs 3.56-3.89 on 256-4096 points.

| pre-registered hypothesis | outcome |
|---|---|
| H1 `sampling_features` incomplete (<50% of the energy inside declared features) | **refuted**: 100.0% of the energy mass is within 2 widths of the declared spatial bump (integrand-weighted radius 0.73 w) |
| H2 it is a high-variance candidate (27-pt median < 50% of converged) | **refuted**: other seeds give median 3.88 (CV 0.35, 1/60 below half); seed 0 gave 0.755 |
| H3 proposal mismatch (>100x density/integrand spread) | **inconclusive**: 22x over the bulk of the mass, between my two criteria |
| H4 the drop is the energy/NEC terms | supported (100%) |
| H5 the fixed selection seed biases topology_like low | **supported**: 120 fresh candidates (rng seed 800), median ratio to a reference (8 x 256-pt) 0.384 at seed 0 vs 0.889 over seeds 1-40 |
| H6 ratio < 0.25 is as common at seed 0 as elsewhere | **prediction refuted**: 12.5% vs 6.3% (Fisher p=0.013); the 2.0x gap missed my 3x "refuted" line |
| H7 the drop is best-of-N selection on noise (typical drop < 0.03) | **refuted, my sub-prediction off by 10x**: the typical candidate drops +0.289 (SD 0.137); best-of-50 adds only ~13% |

So the cause is not a missing feature. For this family the 27-point grid is a *frozen quadrature rule*: with a fixed
seed every candidate with the same feature layout is sampled at the same standardized positions, so the error is
shared rather than averaging out (exploratory: SD across seeds of the family-median ratio 0.48 > SD across candidates
inside one seed 0.39; seed 0 is the 2nd-lowest of 41 seeds; seed-0 median ratio by feature count: k=2 0.25, k=3 0.36,
k=4 0.40, k=5 0.48). Two wasteful details compound it: feature draws are split *equally*, so the winner's weak lapse
bump (which cannot change rho at all with zero shift) took half of them, and draws outside the box are dropped (8 of 27
for the winner).

*Fix (opt-in, defaults bit-identical to before):* `ImportanceGridSpec(weighted_features=True)` shares the feature
draws in proportion to `candidate.sampling_feature_weights` (heuristic strengths: shift A^2/w^2, lapse |A|/w^2,
spatial ||L0-I||/w^2, mixed 70/30 with equal shares) and `truncate_bumps=True` samples Gaussian bumps conditioned on the
box. Both stay unbiased (closed-form test). **Proxy test, 60 fresh candidates** (15 each from four families, seeds
900-903, fitness error vs a 256-pt reference, 21 seeds): pre-registered predictions P-W (weights cut RMS error >= 15% on
topology_like and no family >10% worse), P-T (truncation >= 10%), P-S (both cut the shared seed-level error >= 25%) and
P-0 (|bias| at seed 0 shrinks) were all **supported**: weights -48.5% on topology_like (others +2.0% / -14.5% / -38.9%),
truncation -16.5% pooled, both together -53.6% on the shared component. Fitness is overestimated on average even
after the fix (Jensen: the energy terms are concave in a right-skewed estimate), and seed 0 stays biased on
topology_like (+0.229 -> +0.166): this reduces the problem, it does not remove it.

**End-to-end** (random search, n=400, all families, seeds 800-823, same candidate streams in both arms, judged on the
unchanged baseline held-out grid): pre-registered E1 (held-out mean up >= 0.02), E2 (selection/held-out gap down >= 30%)
and E3 (worst run improves) all **supported**:

| arm | held-out mean | worst run | gap (selection - held-out) |
|---|---|---|---|
| baseline selection grid | 0.432 | 0.039 | +0.036 |
| weighted + truncated | 0.462 | 0.313 | +0.004 |

Paired difference +0.030, 95% bootstrap CI [+0.003, +0.067], Wilcoxon p=0.043. **Read it with these limits:** only 5
of 24 picks changed (all improved, none got worse) so the result rests on a handful of runs, chiefly the two
`topology_like` failures (seeds 806: 0.039 -> 0.366 and 817: 0.119 -> 0.356; the baseline arm reproduced finding 9 twice
on fresh seeds); the new arm's winners are not `topology_like` at all and shift towards `dynamic_pulse` (6 -> 9), so
part of the effect is a fairer comparison across families, not only less noise; the p-value is single-test and
uncorrected; runtime was 47.3 vs 43.9 s per run (shared sandbox, and 27 rather than ~19 points are evaluated per
candidate). Not pre-registered: at the n=200 checkpoint held-out is 0.381 -> 0.388.

*Not done:* the options are library + experiment script only (not in the CLI/API/UI, not the default); no test on
LHS/evolve; the weights are heuristics tuned on rho-like scales and were only validated through fitness error on four
bump-sum families; `matter_first`, `dynamic_pulse` and the Alcubierre-type candidates declare no weights (equal shares,
truncation only).

**12. Replicating finding 11, a `rescore` defect, sparse LHS exposed, and the `dynamic_pulse` boundary** (pre-registrations with outcomes:
`PREREG_finding12.md`, `PREREG_dynamic_pulse_range.md`).

*Replication* (random search, n=400, all families, fresh search seeds 1100-1123, 24 pairs, same design as finding 11):

| arm | held-out mean | worst run | gap (selection - held-out) |
|---|---|---|---|
| baseline selection grid | 0.418 | 0.038 | +0.048 |
| weighted + truncated | 0.436 | 0.275 | +0.016 |

Paired +0.017, 95% CI [-0.008, +0.051], Wilcoxon p=0.27; 4 of 24 picks changed (3 better, 1 worse). Pre-registered: **R1** (>= +0.02) **not met** (and not refuted by my stated criteria: inconclusive), R2 (gap -30%) supported (-67%), R3 (worst run not lower) supported, R4 (>= 3 picks change, >= 2/3 improve) supported, **R5** (no run worse by > 0.05) **refuted**: seed 1122 got 0.099 worse (a `causal_cone_engineering` winner, selection 0.406 / held-out 0.289). By the decision rule written beforehand the variants were **not** wired into the CLI/API/UI. The baseline arm reproduced finding 9's failure on fresh seeds in *two different families* (seed 1102 `proper_distance_shortcut` 0.417/0.038, seed 1120 `topology_like` 0.436/0.080), so the failure is not specific to `topology_like`. Pooled with finding 11 (post hoc, not pre-registered; 48 pairs): +0.024, CI [+0.004, +0.048], p=0.028, 8 better / 1 worse. Secondary, sparse LHS (16 seeds): +0.024, CI [+0.003, +0.051], p=0.046, worst run 0.253 -> 0.384; S1 (not worse) supported, S2 (smaller gain than random) refuted. Reading: finding 11's direction replicates, its size is about +0.02, one new bad pick appeared, and the interval on its own includes zero; the proxy results (grid error) are unaffected.

*A real defect found while building on `rescore`:* CLI runs did not record their scoring grid, and `rescore` validated every run on a fixed +-3 importance grid. For a default CLI run (uniform 5^3 points over +-10) the printed "drop" is then mostly a grid difference: on 24 candidates mean -0.097, SD 0.32, range -0.76..+0.63, Spearman 0.74 between the two grids. Fixed: runs store `config["grid"]`, validation uses the run's own box, and a note says when the grids are not comparable. Shipped alongside: `run-random --rescore-top K`, `GET /runs/{id}/rescore`, a UI input, `--sparse` for `lhs` only (sparse evolve did not beat random), and `grid_mode`/engine selectors on the Explorer and `/candidates/score`.

*`dynamic_pulse` "ceiling on the boundary"* (3000 random candidates, seed 1300): my pre-registration assumed a 10% chance baseline for "outer 10% at either end"; it is 20%, so its D1 test was uninformative (recorded in the file). Against 0.20: amplitude 0.71 of the top 5% in the edge decile (0.93 after re-ranking on 256 points), spatial_width 0.32, t_width 0.18 (chance). The cause is the reward: |amplitude| rises with the FTL ratio (Spearman +0.58) while the family's negative-energy term spans only 0.000-0.009 (FTL term 0.000-0.531). Widening the range would raise fitness by construction, so that arm was not run; the practical consequence is that `dynamic_pulse`'s cross-family rank reflects its range and the FTL-heavy weights.

*Not done in finding 12:* sparse-LHS-only replication at larger n; selection-seed policy; multi-slot sparse spaces; wiring of the variants (finding 13 below did the first and, on the user's instruction, the last).

**13. Sparse-LHS-only replication, the variants wired as `--grid-mode importance_weighted`, and the default-seed check** (`PREREG_finding13.md`). *Later decision (not a result): on the project owner's instruction `importance_weighted` is now the default grid for `--sampler lhs --sparse` and no longer carries the EXPERIMENTAL warning for that combination; the +0.02 bar below was still not met, so this is a judgement. It stays EXPERIMENTAL for random search and untested for evolve.*

*Wiring.* On the user's instruction, and against the rule written in `PREREG_finding12.md` (R5 refuted), the variants are now selectable as `--grid-mode importance_weighted` (CLI), `grid_mode` (API `/runs`, `/candidates/score`) and a "weighted + truncated (experimental)" choice on the Run Search and Explorer pages. `importance` keeps its meaning; every search shows an EXPERIMENTAL warning that states the evidence below. API runs in this mode are recorded as weighted/truncated, so `rescore` reports them correctly and validates on the baseline importance grid.

*Replication* (sparse LHS, n=400, all families, fresh search seeds 1400-1431, 32 pairs; same design as finding 12):

| arm | held-out mean | worst run | gap (selection - held-out) |
|---|---|---|---|
| baseline selection grid | 0.455 | 0.315 | +0.053 |
| weighted + truncated | 0.471 | 0.388 | +0.006 |

Paired +0.016, 95% bootstrap CI [+0.006, +0.029], Wilcoxon p=0.009; 10 of 32 picks changed (9 better, 1 worse by 0.013). Pre-registered: **T1** (>= +0.02) **not met** (not refuted by my stated criteria either: the effect is positive and significant, just smaller than the bar), T2 (gap -30%) supported (-89%), T3 (worst run not lower) supported, T4 (no run worse by > 0.05) supported, T5 (>= 3 picks change, >= 2/3 improve) supported. My wording rule did not cover "T1 not met, T4 holds"; the conservative reading was applied (keep the EXPERIMENTAL label, state the evidence). Pooled with finding 12's sparse-LHS arm (48 pairs, post hoc): +0.019, CI [+0.009, +0.031], p=0.0009, 14 better / 2 worse, largest regression -0.013. By contrast random search (findings 11-12, 48 pairs pooled, post hoc): +0.024, p=0.028 but with one 0.099 regression.

*Default seed.* The CLI/UI `importance` grids use seed `settings.random_seed` (1729); every experiment used seed 0. Pre-registered addendum on the 60 fresh candidates of finding 11: at seed 1729 the RMS fitness error falls from 0.2143 to 0.0968 (-54.8%, bar -15%, C1 supported) and the mean error from +0.1345 to +0.0505 (C2 supported), so the proxy evidence transfers; the baseline default-seed grid is itself biased high (+0.13), as seed 0 was. One seed is one draw of the shared error, so this is weak evidence.

**14. Per-candidate selection seed** (`PREREG_finding14.md`; opt-in `ImportanceGridSpec(seed_per_candidate=True)`, `compare_search_modes.py --sel-per-candidate-seed`).

*Reasoning, written before the run:* with a fixed selection seed the cheap grid's error is shared across candidates (finding 11). A single seed - fixed, or drawn fresh per run - is one draw from that shared component, so a per-*run* seed policy cannot reduce within-run bias (an argument from the data of finding 11, not a test). A per-*candidate* seed (derived from the candidate's parameters) turns the shared error into independent noise; the cost is that neighbouring candidates get unrelated noise, so it was tested for random search only, not for evolve.

*Result* (random search, n=400, fresh seeds 1500-1523, 24 pairs, fixed seed 0 vs per-candidate seed):

| arm | held-out mean | worst run | gap (selection - held-out) |
|---|---|---|---|
| fixed seed 0 | 0.429 | 0.284 | +0.019 |
| per-candidate seed | 0.429 | 0.339 | +0.014 |

Paired +0.001, CI [-0.017, +0.016], Wilcoxon p=0.78; 8 of 24 picks changed (5 better, 3 worse). Pre-registered: **P1** (>= +0.02) **refuted**, P2 (the gap is *not* cut by >= 30%) supported (-26%, near the threshold), **P3** (no run worse by > 0.05) **refuted** (seed 1523: -0.151), **P4** (the `topology_like` + `dynamic_pulse` winner count changes) **refuted** (9 vs 9; other families shifted, e.g. `modified_gravity_sandbox` 3 -> 5). A per-candidate seed relocates the picks without helping on average, consistent with independent noise still being picked by an argmax. *Limit:* this block had little winner's curse to remove (fixed-seed gap only +0.019), so power is low; it does not show that shared error is harmless, only that decorrelating it does not help. Not wired anywhere. Process note: a duplicate worker briefly wrote the fixed-seed file; the 11 overlapping rows were bit-identical and were deduplicated before analysis.

**15. A larger selection budget (125 points) and a correction about defaults** (`PREREG_finding15.md`, `compare_budget.py`, `results/compare_budget_27_vs_125.txt`).

*Correction.* The product's importance budget is `grid_n`^3 points, and the defaults differ: `warp-lab run-random --grid-n` is **5 (125 points)**, while the API's `grid_n` and the UI sliders default to **3 (27 points)**. Every cheap-grid finding (9, 11-14) is at 27 points, so "27 is noisy" applies to the API/UI defaults and to the CLI with `--grid-n 3`; the CLI default of 125 points had not been tested.

*Test* (proxy, same definition as finding 11: fitness error vs a 4x256-point reference, FTL skipped; the first 8 candidates of each of the four families from seeds 900-903 = 32 candidates, selection seeds 1..10, compared with the stored 27-point rows of the same candidates):

| | 27 points | 125 points |
|---|---|---|
| baseline V0: RMS error (M1) / shared component (M2) / mean error | 0.1507 / 0.0628 / +0.0341 | 0.0675 / 0.0299 / +0.0246 |
| weighted + truncated V3 | 0.0912 / 0.0328 / +0.0217 | 0.0341 / 0.0079 / +0.0049 |

Pre-registered, all **supported**: N1 (V0 RMS error falls >= 40%) -55.2%; N2 (V3 still beats V0 by >= 10% at 125 points) **-49.5%**, more than at 27 points (-39.5%), so the variants do not fade at a bigger budget; N3 (V0 stays biased high, > +0.01) +0.0246; N4 (shared component falls >= 40%) -52.4%. At the real selection seed 0 and 125 points the mean error is V0 +0.0287, V3 +0.0128. *Caveats:* 32 candidates, 10 seeds, a proxy metric, not an end-to-end pick test (the variants' end-to-end evidence, findings 11-13, is at 27 points). A rough reading under an *assumed* 1/sqrt(n) law, not measured: V3 at 125 points has about the error V0 would have at ~500 points, and V3 at 27 points about V0's at ~50-60.

**16. Do the cheap-grid failures shrink at the CLI default budget (125 points)?** (`PREREG_finding16.md`).

Random search, n=400, all families, fresh seeds 1600-1623 (24 runs), baseline selection grid at **125 points**, held-out on the unchanged 256-point grid. A *historical* comparison with the three 27-point baseline blocks (72 runs; different seeds). Pre-registered, all **supported**: F1 mean gap (selection - held-out) <= 0.017: **0.0046** (27 points: 0.0339); F2 no run with gap > 0.2: **0 of 24** (27 points: 4 of 72 = 5.6%; weak, since 0 of 24 has probability ~0.25 at that rate); F3 worst held-out >= 0.25: **0.327** (27 points: 0.039, 0.038, 0.284 per block); F4 mean held-out >= the 27-point pooled mean 0.426: **0.443**. The largest 125-point gap is 0.031 (27 points: up to 0.38). *Limits:* one block, different seeds, no variant arm; the *typical* 27-point gap is already small, so rank tests on the gaps do not separate the budgets (Mann-Whitney p=0.21 for gaps, p=0.88 for held-out) - the difference is in the tail and in the mean; cost is about 88 s per run vs about 40 s. Reading: at the CLI default budget the winner's-curse failures of findings 9, 11-14 did not appear in 24 runs; at the API/UI default (27 points) they do (about 1 run in 18). Whether to raise the API/UI default `grid_n` from 3 to 5 is open (a behaviour change).

**17. Multi-slot sparse spaces** (`PREREG_finding17.md`; opt-in `parameter_space(family, sparse=True, slots=k)`, `run_lhs_search(..., sparse_slots=k)`, method `lhs_sparse_multi`).

*Premise.* The sparse space had one bump slot per list (3 shift axes + the lapse), so counts above 1 were unrepresentable, while the generators draw up to `max_bumps_per_axis` (2 for `non_alcubierre_adm` and `modified_gravity_sandbox`, 3 for `causal_cone_engineering`, 1 for the rest). `slots=k` gives each list k slots with their own presence genes, capped per family at that maximum; `slots=1` is bit-identical to the old space (sha256 of every dimension list and 192 LHS candidates equal between old and new code), and a 240-point multi-slot design reaches every count 0..k on every list. Extra cost: more dimensions (`non_alcubierre_adm` slots=2: +24; `causal_cone_engineering` slots=3: +54) at the same point count.

*Result* (sparse LHS, n=400, `non_alcubierre_adm` + `causal_cone_engineering` only, fresh seeds 1700-1723, 24 pairs; pairing by seed only because each arm has its own design):

| arm | held-out mean | worst run | mean selection | gap (selection - held-out) |
|---|---|---|---|---|
| `lhs_sparse` (slots=1) | 0.477 | 0.387 | 0.526 | +0.048 |
| `lhs_sparse_multi` (slots = generator max) | 0.245 | -0.146 | 0.323 | +0.078 |

Paired -0.232, 95% CI [-0.293, -0.170], Wilcoxon p<0.0001, 22 of 24 seeds worse, worst single change -0.619. Pre-registered **M1** (>= +0.02) **refuted**, **M2** (gap not > 30% larger) **refuted** (+60%), **M3** (no run worse by > 0.05) **refuted**, **M4** (worst run not lower) **refuted**. Winners shifted from `causal_cone_engineering` 15 -> 6 to `non_alcubierre_adm` 9 -> 18. Representing every count the random generator can draw made sparse LHS clearly worse at equal budget, by far more than any effect in findings 11-16. Plausible mechanisms, *not tested*: the objective penalizes energy and the best candidates have few bumps, while k slots admit up to 4k bumps (mean 2 per list at k=3 vs 0.5 at k=1); and 200 points in 24-54 more dimensions is a thinner design. *Not done:* `slots=2` only, a prior on the bump count, comparison against random search on the same two families, the all-families run. Provenance note and caveats are in the prereg file; `slots` stays a library option, not wired into dispatch/CLI/API/UI.

**18. What the FTL term and the "static" observer actually measure** (`PREREG_finding18.md`, `observer_and_ftl_audit.py`, `results/observer_and_ftl_audit_seed2024.txt`; background checks in `tests/test_eulerian_density.py` and `tests/test_units.py`). Verified while preparing the physical-energy tooling and reading `docs/REFERENCES.md`:

*The FTL score is the declared velocity.* `evaluate_ftl` sets `coordinate_travel_time = ref_time / v_char` by default, so `ftl_ratio = v_char` by construction. Measured (40 random candidates per family, seed 2024, 125-point grid): for every candidate with a timelike assumed path, `effective_ftl_ratio` equals `|characteristic_velocity|` to <= 2.8e-16 in all families; **only `alcubierre_benchmark` ever exceeds 1.001** (max 4.88); every other family's maximum is <= 1.000 (`dynamic_pulse` 0.57, `non_alcubierre_adm` 0.44, `causal_cone_engineering` 0.84); `matter_first` is 0% timelike. A candidate with no shift declares exactly 1.0 and earns the baseline log(2) term for free. So findings 1-17 compare search methods on a fitness whose speed term is a declared parameter, and the searched populations are sub-luminal or light-speed: they say nothing about the cheapest *superluminal* geometry. This was exploratory first (ad-hoc 27-point run), then committed.

*Two energy densities.* The fitness's `energy_density_static` uses the eigenvector of the *coordinate-basis metric matrix* as its observer (not tensorial, not the Eulerian observer). The Eulerian density `energy_density_eulerian` (new, `n^mu = -g^{mu0}/sqrt(-g^{00})`) matches Alcubierre's closed form `-v^2 (y^2+z^2) f'^2 / (32 pi r^2)` (autodiff to ~1e-7 relative; finite differences ~2e-5) and its integral reproduces the exact analytic value 0.893368 to ~1% (99.9-101.0% over seeds and budgets), which also validates `T = G/(8 pi)` and the importance-grid weights. For the Alcubierre benchmark the static integral is 1.29x the Eulerian one. Pre-registered over 317 random candidates: **O1** (rank correlation >= 0.7) **supported** (Spearman **0.989**); **O2** (static > Eulerian in most families) **refuted** (1 of 8: Alcubierre 1.48; most families ~1.00; `causal_cone_engineering` 0.825; **`dynamic_pulse` 0.570**, i.e. the fitness under-counts the top family's Eulerian negative energy by ~43%); **O3** (an observer disagreement on the sign) **refuted** (0 candidates). Rankings are therefore almost unaffected for the weak-shift random candidates that dominate the searches; absolute energies and cross-family comparisons involving strong-shift candidates should use the Eulerian integral. The fitness was not changed (stored scores keep their meaning); the Eulerian integral is a new `Score` field, not persisted.

*Units.* `units.py` existed but was unused and inconsistent (`energy_density_to_si` divided a `T` density by 8 pi again: a 25x error, caught with Earth's mean density as an independent example). Fixed, extended (`energy_to_si_joules`, `einstein_component_to_energy_density_si`) and exposed as `warp_lab.energy_scale` / `warp-lab energy-scale` (joules at a chosen length scale, orders of magnitude above a budget such as 620 EJ, Pareto flag). At `L = 1 m` the Alcubierre benchmark is ~1.1e44 J (0.63 Jupiter masses), 23 orders of magnitude above that budget; fitting 620 EJ at 1 m needs `I <= 5.1e-24`. Caveats printed with every report: the integral is the naive Eulerian total (Barzegar-Buchert-Vigneron argue it is not a physical mass), the FTL ratio is declared, no quantum-inequality constraint is applied.

*Not done in finding 18:* a geometry-derived FTL measure (done in finding 19) and an energy-per-measured-FTL objective (finding 20); re-running the searches with it is still open: see `docs/HANDOFF.md` section 7.

**19. A geometry-derived FTL measure** (`PREREG_finding19.md`, `ftl_navigation_check.py`, `ftl_navigation_posthoc.py`, `results/ftl_navigation_*`; opt-in `ftl_measure="navigation"`, `physics/navigation.py`, `physics/navigation_jax.py`). Light is propagated through the candidate's own geometry (lattice Dijkstra over the Zermelo/Randers edge equation `g00 dt^2 + 2 g0i dx^i dt + gij dx^i dx^j = 0`, lab frame) and compared with light through the background: `ratio = |B-A| / T_nav` (Olum-style time advance). The old value is kept as `FTLReport.declared_velocity`; the default fitness is unchanged.

*Checks* (against an independent on-axis ray ODE): Minkowski gives exactly 1 and never a spurious advance; Alcubierre v=0.5 / 1.5 / 2 at h=0.25 are within 0.19% / ~0 / 0 of the oracle. *Read with care:* (i) the supersonic agreement is structural (arrival time depends only on the horizon radius, a fixed point of the lattice map for any h; non-commensurate radii give the same result), real first-order error shows only for v=0.5 (+0.19%, optimistic); (ii) the default benchmark measures 2.105 against its declared 2.0 and a subluminal bubble (declared 0.5) measures 1.029, so declared and geometric FTL disagree even in sign; (iii) a **known false negative**: a target behind a v=2 bubble is reached by the continuum (ratio 0.915) but the lattice reports "unreachable" (earliest-label-per-node assumes waiting is possible; fix = time-expanded graph, not done); (iv) valid only for asymptotically flat candidates (a constant shift gives 1+u). Pre-registered predictions: all held except **G5** (JAX no faster than Dijkstra on one CPU core: refuted) and **A5** (held formally, for the wrong reason). No GPU was available, so the JAX solver was only run on CPU.

**20. What a measured time advance costs** (`PREREG_finding20.md`, `constrained_energy_ftl.py` + `run_constrained_energy_ftl.sh`, `results/constrained_energy_ftl_seed1800.{jsonl,txt}`, post-hoc `constrained_energy_ftl_posthoc.py`; library `search/constrained.py`). HANDOFF P0 item 2, pool-and-select form: 30 random candidates per family (seeds 1800+), measured ratio from finding 19 (coarse lattice, fine lattice for flagged ones), energy on a 256-point held-out grid, converted to joules at L = 1 m. `search/constrained.py` provides the constrained view (Deb's feasibility rules, a penalty fitness, the (ratio, energy) Pareto front) and refuses scores made with the declared measure.

*Result.* All 7 pre-registered predictions were supported (H1-H7; H4 only marginally, 0.532 vs 0.5). 6 of 7 non-Alcubierre families produce a measured advantage >= 1.01 (the declared velocity saw none of them; Spearman(declared, advantage) = -0.24). The cheapest feasible candidate costs 3.1e-3 (`dynamic_pulse`, r = 1.02, 3.8e41 J, 20.8 orders above 620 EJ; a t = 0 slice only), 0.217 at r = 1.31 (`alcubierre_benchmark`, 22.6 orders), 0.915 at r >= 2 (23.3 orders). The old fitness's top 10 contains no candidate feasible at eps = 0.05. The 30 random Alcubierre candidates match the ray-ODE oracle to 1.2% at worst.

*Read with care.* H2 (every advantage has NEC violation) is true but vacuous: candidates without an advantage violate the NEC just as often, so it is not a test of Olum / Gao-Wald and cannot catch an evaluator bug. The costs are the cheapest of a random pool at a heuristic probe direction (upper estimates of the minimum, no lower bound), at a 1 m bubble with a 20 m probe, using the naive Eulerian total with no quantum inequality. No optimiser was run on the constrained objective.

**21. The Eulerian observer in the fitness, and a re-check of findings 9-17** (`PREREG_finding21.md`, `observer_recheck.py` + `run_observer_recheck.sh`, `results/observer_recheck_seed9000.{jsonl,txt}`, post-hoc `observer_recheck_posthoc.py`; opt-in `score_candidate(observer="eulerian")`, `physics/observer.py`). The fitness's energy term can now use the slice-normal (Eulerian) density instead of the static-observer one; default unchanged and bit-identical, a non-default choice is recorded in the run config and replayed by `rescore`. Re-check scope: 240 fresh candidates (30 per family, seeds 9000+), the fitness *landscape* and the *grid-noise* structure; **the search-method comparisons of findings 9-17 were not re-run.**

*Result.* All 7 pre-registered predictions were supported: within-family rank agreement 0.998-1.000, the same winner family (`dynamic_pulse`, 10 of 10 shared top-10), finding 18's observer ratios replicated on fresh seeds (`dynamic_pulse` 1.82x, Alcubierre 0.63x), and the selection-grid error of the energy integral is the same size under both observers (ratio 0.86) with `importance_weighted` cutting it by 23% (static) / 35% (Eulerian).

*Read with care.* (i) The rank agreement is mostly because the energy term is small in the fitness (its SD is 1.4% of the fitness SD for `dynamic_pulse`, 15% for `causal_cone_engineering`), not because the two integrals agree (their own Spearman is 0.92-0.94 for those two): the observer is not where the fitness's problem lies, the declared FTL term is. (ii) The fitness shifts were largest for Alcubierre (+0.092) and `causal_cone_engineering` (-0.026), only -0.0015 for `dynamic_pulse` despite its 1.8x energy. (iii) B2 replicates the grid-error mechanism of finding 13, not its held-out fitness gain. (iv) The winner's curse is unchanged (best pick overstated by +0.014 on average, up to +0.094).

**22. Re-running the findings 9-17 comparisons with the measured FTL term and both observers** (`PREREG_finding22.md` incl. Amendment A, `rerun_findings_9_17.py` + `run_rerun_findings_9_17.sh`, `results/rerun_findings_9_17_seed20000.{jsonl,txt}`; opt-in `use_ftl_measure("navigation", ...)`, `physics/ftl_options.py`). Non-adaptive streams (random, sparse LHS, multi-slot sparse LHS), 6 seeds, budget 200, four fitness arms derived from one score per candidate (declared/measured FTL x static/Eulerian observer; the derivation was verified exact).

*Result.* **The measured-FTL fitness is degenerate**: in every run the best candidate is essentially flat spacetime (`matter_first`, measured ratio 1, no energy), held-out fitness exactly ln 2 with SD 0, so all methods tie and no search comparison is possible under it; candidates with a real time advantage score far below flat space because their energy, NEC and horizon penalties dwarf `log1p(r)`. The pre-registered verdicts: C0 (calibration) **refuted**, P1, P2, P3, P5 refuted, P6, P7 supported; by the pre-registration the refuted calibration means none of them is evidence about findings 9-17.

*Read with care.* (i) The declared-FTL arms at 6 seeds are underpowered and noisy (sparse LHS SD 0.139): they neither confirm nor refute findings 9, 15, 16, 17; only finding 13's mechanism replicates (gap -93%, held-out +0.07). (ii) The observer again barely matters (`D-S` vs `D-E` within 0.003). (iii) Finding 14 (per-candidate seed) and the evolution arms were not re-run. (iv) The usable way to put a measured time advantage into the search is the constrained objective (findings 20 and 23), not a bigger `log1p` weight.

**23. Optimisers on the constrained objective** (`PREREG_finding23.md`, `constrained_optimiser.py` + `run_constrained_optimiser.sh`, `results/constrained_optimiser_seed30000.{jsonl,txt}`; `run_evolutionary_search(fitness=...)`, `search/nsga2.py`). The remaining part of HANDOFF P0 item 2: random sampling vs evolve on the penalty fitness vs NSGA-II, 300 evaluations, 6 seeds, measured FTL, cheapest feasible candidate on a held-out grid at eps in {0.01, 0.05, 1.0}.

*Result.* F1 (the constraint is reachable) and F3 (no run within 15 orders of the 620 EJ budget) supported; **F2 refuted** (neither optimiser beats the random pool: median cost ratios 1.56 and 3.64 against a bar of 1/3) and **F4 refuted** (a random run found an Alcubierre-type candidate at r = 2.32 for I = 0.222). Best-found values: 3.7e-4 at eps = 0.01 and 6.5e-3 at 0.05 (`dynamic_pulse`, a t = 0 slice only, 19.9 and 21.1 orders above budget at 1 m) and 0.222 at eps = 1.0 (22.6 orders).

*Read with care.* Evolution is still no better than random (finding 17), now on the constrained objective; the optimisers are more variable, not better. Six random 300-draws put the cost of an r >= 2 Alcubierre-type bubble anywhere from 0.22 to 1.17, so finding 20's 0.915 was one draw. Six seeds cannot resolve a factor-2 advantage. Naive Eulerian total, no quantum inequality, 1 m bubble with a 20 m probe.

**24-25. Pre-registered, queued, NOT RUN: front quality of NSGA-II vs random (24) and fresh-seed replications of findings 13, 14, 16, 17 (25)** (`PREREG_finding24.md`, `PREREG_finding25.md`, `pareto_compare.py`, `paired_replication.py`, `main.py` queue). Both pre-registrations were written before their scripts existed and have **no outcomes yet**: run the queue (`python main.py startup`, container: `docker compose --profile autorun up -d autorun`), read each report only after its PREREG file, and write the outcomes into the PREREG files. Finding 24 compares the held-out hypervolume of the non-dominated sets of `random` and `nsga2` (12 seeds 40700-40711, 300 evaluations, measured FTL; predictions P1-P4). Finding 25 replicates, on seeds that have never been used and with the bars fixed in advance, finding 13 (R13: the +0.02 bar and the gap cut), 16 (R16: the cheap-grid gap), 17 (R17: multi-slot) and 14 (R14: per-candidate seed), plus an exploratory re-look at 9 (R9: no prediction). `paired_replication.py` reproduces finding 13's original numbers on the committed files (+0.0164, CI [+0.006, +0.029], gap ratio 0.11), which doubles as its calibration. The queue also repeats findings 20-23 on fresh seeds against their original thresholds.

## What this does and does not support

* Supported: **the fixed-structure parameter spaces were the main reason LHS and evolve lost to random**: they
  could not express absent bumps. With per-bump presence genes, Latin hypercube goes from far below random in
  `proper_distance_shortcut` (0.165 vs 0.457) to above it (0.519 vs 0.396, suggestive; finding 8).
* Supported: **across all families at equal budget, sparse LHS and random have the same average** (0.437 vs 0.412,
  n.s.; pooled-block random 0.437), but **sparse LHS is far more reliable** (SD 0.066 vs 0.132; worst run 0.334
  vs -0.072) while random has a slightly better upper tail (finding 9). Use random if you want the chance of an
  outlier; use sparse LHS (library option only) if you want a floor.
* Supported (modestly): **re-scoring the top 8 finalists on a fresh, larger grid helps sparse LHS** (+0.030, worst run
  0.172 -> 0.372, no pick got worse) **and does nothing measurable for random** (+0.003) at budget 400
  (finding 10). It is cheap insurance against grid-fooled winners; it did not make either method clearly better than
  the other (exploratory +0.034, n.s.).
* Supported: **evolution does not help at these budgets**, in either space (findings 5-8). Restarts rescue stuck
  evolve runs and beat a single longer run, but at equal total budget did not beat random.
* Not tested: sparse evolve with restarts over all families; multi-slot sparse spaces (counts above 1 per list;
  the single slot may explain why sparse LHS is no better than random across families); per-family niching;
  sign-aware mutation; re-scoring with larger `top_k`, other budgets, or on evolve/restarts picks; the weighted /
  truncated selection grid on LHS, evolve and with larger budgets or other seed blocks (finding 11 is one 24-seed block).
* Not generalizable beyond this fitness (`FitnessWeights` defaults), these families and ranges, and these
  budgets. Sample sizes are small (12-24 per arm) and results differ between seed blocks, so p-values are
  indicative, not conclusive. Seeds 0-11, 100-111, 200-223, 300-323, 400-411, 500-511, 600-623, 700-715 and 800-823 (random-search seeds) are spent;
  rng seeds 800 (the `grid_noise` candidate stream, which is the same stream as random-search seed 800's) and 900-903
  (`compare_grid_variants` candidate streams) are spent too, as are search seeds 1100-1123 (finding 12), 1400-1431 (finding 13), rng seeds 1300-1301 (`dynamic_pulse` checks) and the 1000+ importance-grid seeds used in the diagnosis. Use 1800+ for new search seeds (1500-1523 is finding 14, 1600-1623 finding 16, 1700-1723 finding 17; finding 15 reused the candidate streams of seeds 900-903; rng seed 2024 is the finding-18 audit).

## Literature

The papers this work is measured against (Alcubierre, Natário, Van Den Broeck, Pfenning-Ford, Olum, Gao-Wald,
Lobo-Visser, Finazzi et al., Santiago-Schuster-Visser, Barzegar-Buchert-Vigneron, Bobrick-Martire, Lentz,
Fell-Heisenberg, Warp Factory, ...) are listed with links and notes on what each means for these experiments in
[`../docs/REFERENCES.md`](../docs/REFERENCES.md). Key ones: [Olum, gr-qc/9805003](https://arxiv.org/abs/gr-qc/9805003) (superluminal travel needs
negative energy), [Santiago et al., 2105.03079](https://arxiv.org/abs/2105.03079) (generic warp drives violate the NEC), [Barzegar et al., 2602.16495](https://arxiv.org/abs/2602.16495)
(Eulerian energy, vanishing ADM energy, ambiguity of the "total" energy).
