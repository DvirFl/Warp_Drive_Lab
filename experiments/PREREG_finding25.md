# Pre-registration and outcomes for finding 25: fresh-seed replications of findings 13, 14, 16, 17 (and an exploratory re-look at 9)

Written before `experiments/paired_replication.py` existed and before any run of this block; the runs are queued in `main.py`. Each replication reuses the original harness (`compare_search_modes.py`, budget 400, checkpoint
400, held-out grid as in the originals) on seeds that have never been used, with bars fixed here from the originals' numbers (experiments/README.md). Arms of one comparison use the same seeds (paired).

## 1. Design
| ID | Original | Arms (same seeds) | Seeds |
|---|---|---|---|
| R13 | finding 13: sparse LHS +0.016 (T1 bar +0.02 missed by 0.004), pooled +0.019, gap -83% to -89% | `lhs_sparse` baseline vs `--sel-weighted --sel-truncate` | 40100-40147 (48) |
| R16 | finding 16: random at 27 points gap 0.0339 vs 0.0046 at 125, failures (gap > 0.2) 4/72 vs 0/24 | `random` at 27 vs `--sel-points 125` | 40000-40023 (24) |
| R17 | finding 17: multi-slot sparse LHS -0.232 (p < 0.0001) | `lhs_sparse` vs `lhs_sparse_multi` (one file) | 40200-40223 (24) |
| R14 | finding 14: per-candidate selection seed +0.001 | `random` vs `--sel-per-candidate-seed` | 40300-40323 (24) |
| R9 (exploratory) | finding 9: sparse LHS vs random +0.025 (CI -0.029..+0.088) at 400 | `random` vs `lhs_sparse` (one file), all families | 40400-40423 (24) |

## 2. Predictions (pre-registered)
* **R13-a.** Paired mean held-out difference (weighted+truncated - baseline) is >= +0.02 and the bootstrap 95% CI (10,000 resamples, seed 0) excludes 0. **R13-b.** The weighted arm's mean gap (selection - held-out) is <= 0.3 x the baseline's.
* **R16-a.** The mean gap at 125 points is <= 0.25 x the mean gap at 27 points. **R16-b.** At most 0 of 24 runs have a gap above 0.2 at 125 points (the 27-point count is reported, no bar: the original rate of 5.6% gives only ~1.3 expected).
* **R17.** The mean held-out fitness of `lhs_sparse_multi` is lower than `lhs_sparse` by at least 0.10, one-sided Mann-Whitney p < 0.05.
* **R14.** |paired mean held-out difference| < 0.03.
* **R9:** no prediction; report the paired mean difference with its bootstrap CI and the winner families per method.

## 3. What would change my mind
Any refuted bar means the original finding did not replicate at this scale; the originals' effect sizes and these new ones should then be pooled and reported together (not replaced). R13-a refuted despite R13-b holding would say the gap mechanism
is real but the held-out gain is smaller than +0.02, which is what finding 13 already suggested; the promotion of `importance_weighted` for sparse LHS stays a judgement either way.

## OUTCOMES
(to be appended after the run)
