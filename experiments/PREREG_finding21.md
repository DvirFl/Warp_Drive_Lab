# Pre-registration and outcomes for finding 21: the Eulerian observer in the fitness, and what it does to findings 9-17 (HANDOFF section 7, P0 item 3)

Written before `experiments/observer_recheck.py` existed and before any candidate of this block was scored. State of the world: `score_candidate(observer="eulerian")` /
`use_observer` exist (`physics/observer.py`), default unchanged, 6 unit tests pass; no experiment has been run on it. Thresholds are my guesses, not fitted values.

## 0. Question and scope

P0 item 3 asks for the opt-in observer and "a re-check of findings 9-17". Findings 9-17 compare *search methods* (sparse LHS vs random, importance grids, per-candidate seeds,
budgets, multi-slot spaces) on a fitness whose energy term is the static-observer integral. Re-running every search under the new observer would take days on the one core available here,
so this round re-checks the two things the observer can change in those findings: (A) the **fitness landscape** (does the ranking of candidates, within and across families, survive?) and
(B) the **grid-noise structure** that findings 11-16 are about (is the selection-grid error of the energy term, and the benefit of `importance_weighted`, the same under the Eulerian
integral?). **Not done and not claimed:** no search-method comparison was re-run; whether "sparse LHS vs random" (finding 9), the evolution null (finding 17) etc. hold under the Eulerian
fitness is *not* established by this round (the opt-in now makes those re-runs possible: wrap a search in `use_observer("eulerian")`). Default fitness and stored scores are unchanged.

## 1. Definitions fixed before the run

* **Pool.** 8 families (all but `minkowski`), 30 candidates each, `sample_candidate(family, default_rng(9000 + 1000 * family_index + k))` (a fresh block: 1800-8829 were used by finding 20).
* **Grids** (numeric backend, half-extent 3): `S` = importance grid, 125 points, seed 0 (the CLI default); `SW` = the same with `weighted_features` and `truncate_bumps` (`importance_weighted`);
  `H` = held-out importance grid, 256 points, seed 12345.
* **Fitness.** `aggregate_fitness` with default weights and the **declared** FTL measure (unchanged), so the only difference between the arms is the energy term: static arm uses
  `Score.negative_energy_integral`, Eulerian arm uses the Eulerian integral. Each grid is scored once in static mode and the Eulerian fitness is derived by substituting the
  Eulerian integral for the energy term; this equals `observer="eulerian"` by construction and is verified inside the run on the first 2 candidates per family (fitness difference < 1e-9).
* `I_s`, `I_e`: static and Eulerian negative-energy integrals. "Valid with energy": valid and `I_s > 1e-6` and `I_e > 1e-6` on `H`.

## 2. Predictions (pre-registered; each with its refutation condition)

**Part A - landscape (grid `H`).**
* **A1 (within-family ranking).** Spearman(static fitness, Eulerian fitness) over the valid candidates of a family is `>= 0.9` for each family other than `alcubierre_benchmark` and `dynamic_pulse`
  (families whose fitness is constant, e.g. no energy at all, are reported as not testable), and `>= 0.7` for those two. Refuted if any family is below its bar.
* **A2 (cross-family ranking).** The family with the highest mean held-out fitness is the same under both observers, and at least 7 of the pooled top 10 candidates by held-out fitness are common to both.
  Refuted otherwise.
* **A3 (replication of finding 18 on fresh seeds).** Median `I_e / I_s` over valid-with-energy candidates is `>= 1.3` for `dynamic_pulse` (finding 18: 1/0.57 = 1.75), `<= 0.85` for `alcubierre_benchmark`
  (finding 18: 1/1.48 = 0.68), and in `[0.9, 1.1]` for each family with at least 10 valid-with-energy candidates other than `causal_cone_engineering` (finding 18: 1/0.825 = 1.21, excluded from this bar).
  Refuted by any violated bar.
* **A4 (direction of the fitness change).** Under the Eulerian observer the held-out fitness of at least 80% of the valid-with-energy `dynamic_pulse` candidates goes **down**, and of at least 80% of
  the valid-with-energy `alcubierre_benchmark` candidates goes **up**. Refuted otherwise.

**Part B - grid-noise structure (findings 11-16).** Relative error of the energy integral on a selection grid against `H`: `|I_sel - I_H| / I_H`, over valid-with-energy candidates.
* **B1 (the noise is comparable).** median error(Eulerian) / median error(static) on `S` lies in `[0.67, 1.5]`. Refuted outside that interval (then findings 11-16's error magnitudes do not transfer).
* **B2 (`importance_weighted` still helps).** Median relative error on `SW` is `<=` that on `S`, under the Eulerian observer, and also under the static one (a replication of finding 13's mechanism on
  new candidates). Refuted if either is larger.
* **B3 (the tail).** The share of candidates with relative error `> 0.5` on `SW` is `<=` that on `S`, under the Eulerian observer. Refuted if larger.

Reported whatever they show (no prediction): per-family Spearman and mean fitness under each observer, the pooled top 10 under each, the mean selection-minus-held-out fitness gap of the single best pick
per family under each observer (n = 7: descriptive only), and counts of valid candidates.

## 3. What would change my mind
* A1 or A2 refuted: rankings differ more than finding 18's 0.989 suggested, so findings 9-13's method comparisons should be re-run under `use_observer("eulerian")` before the fitness default moves.
* B1 or B2 refuted: the grid-noise findings (11-16) and the `importance_weighted` promotion rest on the static observer's error structure and need their own Eulerian replication.
* A3 refuted for a family: finding 18's observer ratios were block-specific.

## OUTCOMES (240 candidates, seeds 9000 + 1000 x family index + k; `results/observer_recheck_seed9000.{jsonl,txt}`, post-hoc `..._posthoc_seed9000.txt`)

**Disclosure:** before the real run I ran the pipeline once on a 16-candidate dev block (seed 99); its numbers were discarded but I saw that all predictions held there. All 240 candidates were valid
(0 errors). The opt-in feature agrees with the substitution used in the run exactly (16 candidates scored both ways: worst fitness difference 0.00e+00).

| ID | Prediction | Outcome (graded mechanically by `observer_recheck.py report`) |
|---|---|---|
| A1 | within-family Spearman(static, Eulerian fitness) >= 0.9 (>= 0.7 for Alcubierre, `dynamic_pulse`) | **Supported**: 0.998-1.000 in every family. **But see reading 1.** |
| A2 | same top family; >= 7 of the pooled top 10 shared | **Supported**: `dynamic_pulse` under both; 10 of 10 shared (the top 10 are all `dynamic_pulse`). |
| A3 | replication of finding 18's ratios on fresh seeds | **Supported**: median `I_e/I_s` `dynamic_pulse` 1.815 (finding 18: 1.75), `alcubierre_benchmark` 0.628 (0.68), `causal_cone_engineering` 1.158 (1.21, excluded from the bar), all other families 1.000-1.013. |
| A4 | `dynamic_pulse` fitness down and Alcubierre up for >= 80% | **Supported**: 100% and 100%. **But see reading 2.** |
| B1 | median selection-grid error ratio Eulerian/static in [0.67, 1.5] | **Supported**: 0.856 (median relative error 0.0495 vs 0.0578; n = 238). |
| B2 | `importance_weighted` median error <= `importance`, both observers | **Supported**: static 0.0578 -> 0.0445 (-23%), Eulerian 0.0495 -> 0.0320 (-35%). |
| B3 | share with error > 0.5 on `SW` <= on `S` (Eulerian) | **Supported**: 0.4% (1 of 238) -> 0%. |

**Reading 1 - A1 and A2 are mostly "the energy term is small", not "the observers agree" (post-hoc).** The energy *integrals* rank less alike than the fitness does (Spearman(`I_s`, `I_e`): 0.922 `causal_cone_engineering`,
0.943 `dynamic_pulse`, >= 0.992 elsewhere), yet the fitness Spearman is >= 0.998 because the energy term (`0.25 log1p(I)`) carries little of the within-family spread: SD 0.0015 against a fitness SD of 0.109
for `dynamic_pulse` (1.4%), 0.047 against 0.321 for `causal_cone_engineering` (15%), 0.24 against 0.62 for Alcubierre. Under the current weights the fitness is dominated by the other terms (the declared FTL
velocity above all, findings 12 and 18), so swapping the observer barely changes *which* candidates are selected. It is not where the fitness's problem lies.

**Reading 2 - the fitness shifts are not where the handoff expected.** Mean held-out fitness shift (Eulerian minus static): Alcubierre +0.092, `causal_cone_engineering` -0.026, every other family within 0.003, and
`dynamic_pulse` only -0.0015 even though its Eulerian energy is 1.8x the static one (its energy is tiny, so the log term barely moves). The inherited expectation "small changes except `dynamic_pulse` and
`alcubierre_benchmark`" was right about Alcubierre and wrong about the size for `dynamic_pulse`; `causal_cone_engineering` was the unexpected second mover. For *absolute* energies (joules, finding 20) the 1.8x
still matters, and finding 20 already used the Eulerian integral.

**What this does to findings 9-17.** Their *landscape* premise survives: rankings within and across families are unchanged by the observer, the winner family is unchanged, and the grid-noise structure
(error size, benefit of `importance_weighted`) is the same under the Eulerian integral, so findings 11-16's mechanisms transfer. That is a statement about ranks and grid error, **not** a re-run of their
search-method comparisons (sparse LHS vs random, per-candidate seeds, budgets, multi-slot, evolution): those were not repeated under `use_observer("eulerian")`, and B2 is a *grid-error* replication, not a
replication of finding 13's held-out *fitness* gain. The winner's curse is unchanged too: the best pick per family is overstated by +0.0141 (static) / +0.0136 (Eulerian) on average and by up to +0.094 (n = 8, descriptive).

**Not tested here:** any search run under the Eulerian fitness, the observer inside the *constrained* objective (finding 20 already uses the Eulerian integral), observers other than these two (e.g. the WEC/DEC
observer sets keep their own definitions), and the fitness with the measured FTL term (finding 19) instead of the declared one.
