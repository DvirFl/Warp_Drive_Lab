# Pre-registration and outcomes for finding 15: does a larger selection budget (125 points) change the cheap-grid error and the variants' value?

Written in order; each block was written to this file *before* the run it describes; "OUTCOMES" blocks are appended afterwards.

## Premise check (done before writing this)
Defaults of the product's importance budget (n_points = grid_n^3): CLI `run-random --grid-n` = 5 -> 125 points; API `grid_n` = 3 and UI sliders = 3 -> 27
points. Every cheap-grid finding (9, 11-14) is at 27 points, so it applies to the API/UI defaults (and the CLI with --grid-n 3) but the CLI default of
125 points has never been tested. The docs only say "27 points is noisy", which is correct but incomplete.

## Design
The first 8 candidates of each of the four families of finding 11's proxy test (32 candidates; the same rng streams, seeds 900-903, so keys
`family:0..7` are identical candidates with identical stored 4x256-point reference fitness). Same error definition as finding 11 (fit - ref, FTL
skipped). Budget 125 points, selection seeds 0..10 (seed 0 = real selection seed, seeds 1..10 = "random seeds"), variants V0 (baseline) and V3
(weighted + truncated). Compared with the stored 27-point rows of the same 32 candidates, seeds 1..10 only (so M2 is over 10 seeds in both).
Metrics as in finding 11: M1 RMS error over candidates x seeds 1..10; M2 SD over those seeds of the candidate-mean error (shared component); bias =
mean error over seeds 1..10.

## Predictions
N1 V0's RMS error (M1) at 125 points is lower than at 27 points by >= 40% (a pure Monte-Carlo 1/sqrt(n) rule would give -54%).  Refuted if < 20%.
N2 V3's M1 at 125 points is still lower than V0's M1 at 125 points by >= 10%.   Refuted if < 3% (the variants matter little at a larger budget).
N3 V0 at 125 points still overestimates fitness on average: bias > +0.01.       Refuted if |bias| <= 0.01.
N4 V0's shared component M2 at 125 points is lower than at 27 by >= 40%.        Refuted if < 20%.

## OUTCOMES (32 common candidates, seeds 1..10; results/grid_variants_125pts_seeds900-903.jsonl vs grid_variants_seeds900-903.jsonl; results/compare_budget_27_vs_125.txt)
V0: 27 pts M1 0.1507, M2 0.0628, bias +0.0341 | 125 pts M1 0.0675, M2 0.0299, bias +0.0246.
V3: 27 pts M1 0.0912, M2 0.0328, bias +0.0217 | 125 pts M1 0.0341, M2 0.0079, bias +0.0049.
N1 SUPPORTED: V0 M1 -55.2% from 27 to 125 points (>= 40% predicted; pure 1/sqrt(n) would give -54%).
N2 SUPPORTED: V3 vs V0 at 125 points -49.5% (>= 10% predicted) - larger than at 27 points (-39.5%): the variants do not fade at a bigger budget.
N3 SUPPORTED: V0 bias at 125 points +0.0246 (> +0.01): fitness is still overestimated on average (Jensen).
N4 SUPPORTED: V0 shared component M2 -52.4%.
At the real selection seed 0 and 125 points the mean error is V0 +0.0287, V3 +0.0128 (one draw of the shared component).
Caveats: 32 candidates (first 8 per family), selection seeds 1..10 only (so M2 is over 10 seeds), proxy metric (fitness error vs a 256-point reference,
FTL skipped), not an end-to-end pick test. Rough reading, under an assumed 1/sqrt(n) law and therefore NOT measured: V3 at 125 points has about the
error V0 would have at ~500 points; V3 at 27 points about V0's error at ~50-60 points.
