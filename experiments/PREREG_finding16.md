# Pre-registration and outcomes for finding 16: do the cheap-grid winner's-curse failures shrink at the CLI default budget (125 points)?

Written in order; each block was written to this file *before* the run it describes; "OUTCOMES" blocks are appended afterwards.

## Context (written before running)
Finding 15 (proxy): 125 points cut the baseline fitness-error RMS 55% vs 27 points. All end-to-end failures (findings 9, 11-14) are at 27 points.
Reference at 27 points, random search n=400 with the baseline selection grid (seeds 800-823, 1100-1123, 1500-1523; 72 runs): mean gap
(selection - held-out) 0.036 / 0.048 / 0.019 (pooled ~0.034); runs with gap > 0.2: 806, 817, 1102, 1120 (4 of 72 = 5.6%); worst held-out
0.039 / 0.038 / 0.284. Cost note: a 125-point run takes roughly 4x as long, so only the baseline arm is run (no variant arm), one method.

## Design
Random search, n=400, all supported families, FRESH search seeds 1600-1623 (24), selection grid = importance, 125 points, seed 0, baseline sampler
(no variants). Held-out: unchanged baseline 256-point grid, seed 12345. Not paired with the 27-point blocks (different seeds): a historical comparison.

## Predictions
F1 mean gap (selection - held-out) over the 24 runs is <= 0.017 (half of the pooled 27-point value).   Refuted if > 0.034 (no better than 27 points).
F2 no run has a gap > 0.2.   Refuted if any does. (Weak: the 27-point rate of 5.6% gives P(0 of 24) ~ 0.25 by chance alone.)
F3 the worst held-out run is >= 0.25.   Refuted if < 0.15.
F4 mean held-out is at least as high as the 27-point baseline blocks' pooled mean (0.426 = mean of 0.432, 0.418, 0.429).  Refuted if lower by > 0.02.

## OUTCOMES (random search, n=400, seeds 1600-1623, 125-point baseline selection grid; rep16_random_125pts_400_seeds1600-1623.jsonl; 24 rows, no duplicates)
125 points: mean held-out 0.443 (min 0.327, median 0.434); mean gap (selection - held-out) 0.0046 (SD 0.012, max 0.031); runs with gap > 0.2: 0 of 24.
27-point baseline blocks pooled (72 runs): mean held-out 0.426, mean gap 0.0339, runs with gap > 0.2: 4 of 72 (5.6%).
F1 SUPPORTED: mean gap 0.0046 <= 0.017 (refutation line 0.034).   F2 SUPPORTED: no run with gap > 0.2 (weak: P(0 of 24) ~ 0.25 at the 27-point rate).
F3 SUPPORTED: worst held-out 0.327 >= 0.25.   F4 SUPPORTED: mean held-out 0.443 >= 0.426.
Caveats (stated plainly): a HISTORICAL comparison on different seeds, one block of 24; the typical 27-point gap is already small, so a rank test on the
gaps does not separate the budgets (Mann-Whitney p=0.21 for gaps, p=0.88 for held-out): the difference is in the tail (27-point gaps reach 0.38; the
125-point maximum is 0.031) and in the mean. Cost: 87.7 s per run vs about 40 s at 27 points. The winner families at 125 points: dynamic_pulse 7,
proper_distance_shortcut 7, modified_gravity_sandbox 5, non_alcubierre_adm 4, causal_cone_engineering 1 (no topology_like).
