# Pre-registration and outcomes for finding 22: re-running the findings 9-17 comparisons with the measured FTL term, under both observers (HANDOFF P0 items 1-3)

Written before `experiments/rerun_findings_9_17.py` existed and before any candidate of this block was scored. State of the world: `use_ftl_measure("navigation", ...)`
(`physics/ftl_options.py`) and `use_observer` exist and are tested; findings 9-17 used the declared FTL term and the static observer; no run of this block exists. The
numbers I rely on for calibration are the stored original results (pooled held-out means and gaps at the 200-candidate checkpoint, section 2). Thresholds are my guesses.

## 0. What is re-run, and what is not

Re-run (same candidate streams as the harness, `compare_search_modes._stream`): sparse LHS vs random (findings 9, 12), `importance_weighted` for sparse LHS (13), per-candidate selection seed
(14), the larger selection budget and the cheap-grid gap (15, 16), multi-slot sparse spaces (17). Each is judged on the held-out grid exactly as in the originals.
**Not re-run, and therefore not covered by anything below:** the evolution arms (finding 9's `evolve`, finding 17's evolution null and the follow-ups A-E: an evolver adapts to the fitness, so it
needs separate runs per arm), the finalist re-scoring procedure (10), the grid-noise diagnostics for the energy term (11; covered by finding 21 part B), finding 12's `dynamic_pulse` boundary and
`rescore` defect, and finding 13's default-seed check. Scale is reduced against the originals (budget 200 instead of 400, 12 seeds instead of 16-32), so absolute numbers are comparable only through
the calibration arm and effect sizes below the originals' noise cannot be resolved.

## 1. Design fixed before the run

* **Arms** (all use `aggregate_fitness` with default weights): `D-S` = declared FTL, static observer (the historical fitness; the calibration arm); `D-E` = declared, Eulerian; `M-S` = measured FTL
  (`ftl_measure="navigation"`, lattice h = 0.5, pad 3, half-width 3: the finding-20 coarse setting), static; `M-E` = measured, Eulerian.
* **Streams** (non-adaptive, so identical across arms; 12 seeds 20000-20011, 200 candidates over all 8 non-trivial families, checkpoints 50, 100, 200): `random` (`_stream("random")`), `lhs_sparse`,
  `lhs_sparse_multi`. **Configs** (selection grid, half-extent 3, seed 0 unless stated): `R27` random + importance 27; `R27W` random + importance_weighted 27; `R27P` random + per-candidate seed 27; `R125`
  random + importance 125; `LS27` sparse LHS + importance 27; `LS27W` sparse LHS + importance_weighted 27 (the promoted default); `LSM27` multi-slot sparse LHS + importance 27.
* **Pairing.** Each candidate is scored once per selection grid in navigation mode; the four arm fitnesses are derived by substituting the arm's FTL term (declared: `declared_velocity` if the straight path is
  timelike else 0; measured: the navigation ratio) and energy term (static or Eulerian integral) into the score. Verified inside the run on the first 10 candidates of every stream by scoring them directly
  under each ambient arm (`use_ftl_measure`/`use_observer`): worst fitness difference must be < 1e-9.
* **Judging.** At each checkpoint the arm's best candidate by selection fitness is re-scored on the held-out grid (importance, 256 points, seed 12345); held-out fitness and the selection-minus-held-out gap
  are the outcomes. The checkpoint-200 values, pooled over the 12 seeds, are the primary numbers. "Gap failure" = gap > 0.2.
* Mann-Whitney tests are one-sided where a direction is predicted; they compare independent streams (different candidates), paired comparisons (same stream, different config) use the seed pairing.

## 2. Calibration targets (stored originals, old fitness, checkpoint 200, pooled blocks)

random 27-point baseline 0.398 (72 runs, mean gap +0.0226; winners `dynamic_pulse` 28 of 72, `proper_distance_shortcut` 20); random 125-point 0.381 (gap +0.0015); random per-candidate seed 0.376 (gap +0.0131);
sparse LHS baseline 0.404 (48 runs, gap +0.0697); sparse LHS weighted + truncated 0.427 (gap +0.0118); multi-slot sparse LHS 0.175 (24 runs, gap +0.0939).

## 3. Predictions (pre-registered; each with its refutation condition)

* **C0 (calibration).** In arm `D-S` the held-out mean at checkpoint 200 lies within 0.08 of the stored value for `R27` (0.398), `LS27` (0.404) and `LS27W` (0.427), within 0.10 for `LSM27` (0.175); `R125`'s mean
  gap is <= 0.02 and `R27`'s is in [0, 0.06]. Refuted by any miss: the harness or definitions have drifted, and nothing else below may be read until that is understood.
* **P1 (finding 17).** `LSM27` held-out mean is below `LS27`'s in every arm, one-sided Mann-Whitney p < 0.05 in each arm. Refuted otherwise.
* **P2 (findings 15, 16).** `R125`'s mean gap is <= 0.5 x `R27`'s mean gap in every arm, with `R27`'s gap > 0 in every arm. Refuted otherwise.
* **P3 (finding 13).** `LS27W`'s mean gap is <= 0.7 x `LS27`'s in every arm, and `LS27W` - `LS27` mean held-out fitness is >= 0 in at least 3 of the 4 arms. Refuted if either fails.
* **P4 (finding 14).** |mean held-out `R27P` - `R27`| < 0.03 in every arm. Refuted by any arm at or above 0.03.
* **P5 (finding 9, direction only; the original was inconclusive: +0.025, CI -0.029..+0.088).** `LS27` mean held-out >= `R27` mean in arm `D-S` and in at least 3 of the 4 arms. No significance is claimed.
* **P6 (the FTL term decides who wins).** The share of `dynamic_pulse` among the `R27` winners at checkpoint 200 (pooled seeds) falls by at least 15 percentage points from `D-S` to `M-S`. Refuted otherwise.
* **P7 (the observer is not what matters for these conclusions).** For every comparison in P1-P5 the sign of the effect is the same under the static and Eulerian observer within each FTL term (`D-S` vs `D-E`,
  `M-S` vs `M-E`), and the `dynamic_pulse` winner share of `R27` differs by at most 10 percentage points between observers within each FTL term. Refuted by any sign flip or shift.

Reported whatever they show (no prediction): the held-out mean, SD, gap and gap-failure count per config and arm at all three checkpoints; winner family shares per config and arm; the rank of the
original configurations (best config per arm); the arm-to-arm Spearman of per-seed picks.

## 4. What would change my mind
* C0 refuted: stop; the re-run is not a re-run.
* P1 or P2 refuted under a measured arm: the corresponding finding's conclusion was specific to the declared fitness and must be re-stated.
* P6 refuted: the declared FTL term is not why `dynamic_pulse` and similar families win, and finding 18's explanation needs revisiting.
* P7 refuted: the Eulerian observer is not a harmless change for the search conclusions, and its opt-in must come with that caveat.

## Amendment A (written before any result of this block existed; supersedes sections 1 and 3 where they differ)

Reason: background jobs in this environment are killed at turn boundaries and the full design (12 seeds, 7 configs) needs ~3 hours; the stored originals only have checkpoints 200 and 400, so the budget stays 200.
* **Seeds: 6 (20000-20005)** instead of 12. **Configs dropped:** `R27P` (finding 14, per-candidate seed: null in the original, +0.001) and `R27W`. Hence **P4 is withdrawn** (finding 14 is NOT re-run) and the
  remaining configs are `R27`, `R125`, `LS27`, `LS27W`, `LSM27`.
* **C0 tolerances widened** because six seeds have a standard error of about 0.05: within **0.10** for `R27`, `LS27`, `LS27W` and **0.12** for `LSM27`; the gap conditions are unchanged.
* **P6 pools** the `R27` and `R125` winners (12 per arm instead of 6, so shares move in 8-point steps): the `dynamic_pulse` share falls by at least 15 percentage points from `D-S` to `M-S`.
* P7's winner-share condition uses the same pooled `R27`+`R125` shares as P6. P1, P2, P3 and P5 are unchanged. With six seeds, P1's significance bar (one-sided Mann-Whitney p < 0.05 per arm) needs a near-complete separation of the two methods, which the original effect (-0.23) makes plausible but not certain.
* Calibration values at checkpoint 200 are unchanged (section 2).

## OUTCOMES (6 seeds 20000-20005, 18 units, budget 200; `results/rerun_findings_9_17_seed20000.{jsonl,txt}`)

**Disclosure:** a 60-candidate dev block (seed 99) preceded the real run; it suggested that the measured-FTL arms give one dominant winner and that is what the real block shows. The in-run derivation check is exact
(derived arm fitness vs direct ambient scoring, first 10 candidates of every stream, first 2 seeds: worst difference 0.00e+00). The worker was killed by environment restarts several times and resumed
per unit; no unit was recomputed or discarded.

| ID | Verdict (graded mechanically) | What the numbers are |
|---|---|---|
| C0 | **REFUTED** | `D-S` means vs the stored originals: `R27` 0.391 (0.398), `LS27W` 0.362 (0.427), `LSM27` 0.241 (0.175) are within tolerance; **`LS27` 0.292 vs 0.404 is outside** (difference -0.112 against 0.10; its SD is 0.139 over 6 seeds, so the standard error is ~0.057 and the miss is about two of them); `R125` gap +0.0024 ok; **`R27` gap is -0.0010, just below the registered lower bound of 0**. |
| P1 | **REFUTED** | `D-S` / `D-E`: `LSM27` - `LS27` = -0.050 / -0.052, one-sided p = 0.44 (the original effect was -0.23); `M` arms exactly 0.000 (see reading 1). |
| P2 | **REFUTED** | `R27`'s mean gap is not positive on these seeds (-0.0010 / -0.0024) and `R125`'s is +0.0024 / +0.0025; `M` arms 0 / 0. |
| P3 | **REFUTED** by the strict condition, **direction replicated on the `D` arms** | `LS27W` gap 0.0081 vs `LS27` 0.1137 (-93%; originals: -83% to -89%) and held-out +0.070 / +0.069; on the `M` arms both gaps are exactly 0, which fails the condition "gap > 0" by construction. |
| P5 | **REFUTED** | `LS27` - `R27` = -0.099 on the `D` arms (originally +0.025 at 400 and +0.061 at 200, both inconclusive); 0 on the `M` arms. |
| P6 | **SUPPORTED** | `dynamic_pulse` is 58% of the pooled `R27`+`R125` winners under `D-S` and 0% under `M-S`, but only because every `M-S` winner is `matter_first` (reading 1). |
| P7 | **SUPPORTED** | no sign flips between observers; `dynamic_pulse` share shift 8 points (`D`) and 0 (`M`). Trivially true for the `M` arms. |

By the pre-registration, C0 refuted means nothing else may be read until it is understood. **So none of the verdicts above is evidence that a finding of 9-17 is confirmed or overturned.** What can be said is below.

**Reading 1 - the measured-FTL fitness is degenerate.** In all four `M` cells of every config and every seed the held-out fitness is 0.693 (= ln 2 = log1p(1)) with SD 0.000, and all 24 `M` winners are `matter_first`
(measured ratio exactly 1, no energy): the best candidate under the measured fitness is essentially flat spacetime. In an 80-candidate sample of the random stream (34 with a measured ratio above 1.01) none reached
ln 2; the Alcubierre-type candidates (r about 4) score -1.1 to -2.0 because their energy, NEC and horizon penalties dwarf `log1p(r)`. So putting the measured ratio into `aggregate_fitness` does not make the search hunt
for time advantage, it makes it hunt for nothing, and **no search-method comparison is possible under it: every method ties.** The findings 9-17 comparisons were therefore NOT re-run under a measured-FTL fitness in any meaningful
sense; the constrained formulation (finding 20; finding 23 for optimisers) is the usable one.

**Reading 2 - the declared-FTL re-run is underpowered and noisy.** Six seeds do not reproduce the originals' magnitudes for sparse LHS (SD 0.139 vs 0.065 for random, one run with a gap above 0.2) and cannot confirm or refute
findings 9, 15, 16 or 17; the one result that replicates cleanly is finding 13's mechanism (the weighted-and-truncated grid cuts the sparse-LHS gap by 93% and raises held-out fitness by 0.07). Treat the `D` arms as a
failed calibration, not as new evidence.

**Reading 3 - the observer again barely matters.** `D-S` and `D-E` agree to within 0.003 in every held-out mean, gap and winner list (the energy term is small in the fitness, finding 21).

**Not tested here:** any evolution arm, finding 14 (withdrawn by Amendment A), finding 10's rescoring, finding 11's diagnostics, a measured-FTL fitness with different weights or a thresholded reward, and more seeds.
