# Pre-registration and outcomes for finding 17: multi-slot sparse spaces

Written in order; each block was written to this file *before* the run it describes; "OUTCOMES" blocks are appended afterwards.

## Premise check (done before writing this)
`parameter_space(family, sparse=True)` had ONE bump slot per list (3 shift axes + the lapse), so counts above 1 were unrepresentable, while the
generators draw up to `max_bumps_per_axis` = 2 (non_alcubierre_adm, modified_gravity_sandbox), 3 (causal_cone_engineering), 1 (the rest).
Implemented (library, opt-in): `parameter_space(family, sparse=True, slots=k)`, `latin_hypercube_candidates(..., slots=k)`,
`run_lhs_search(..., sparse_slots=k)`. `slots=1` is bit-identical to the old space (sha256 of 192 LHS candidates + every dimension list identical
between the old and new code); extra slots append after each list's first slot; k is capped per family at the generator maximum.
Mechanical facts already tested: 240-point multi-slot LHS reaches every count 0..k on every list for non_alcubierre_adm and causal_cone_engineering.
Cost of the larger space: more dimensions (non_alcubierre_adm slots=2: +24; causal_cone_engineering slots=3: +54), same number of points.

## Design
Sparse LHS, n=400, families non_alcubierre_adm + causal_cone_engineering only (the two where counts above 1 matter most; 200 candidates each),
FRESH search seeds 1700-1723 (24), selection grid 27 pts seed 0, baseline sampler (no variants). Arm A = `lhs_sparse` (slots=1);
Arm B = `lhs_sparse_multi` (slots = each family's generator maximum). Held-out: unchanged baseline 256-point grid, seed 12345. Paired by seed
(each arm has its own LHS design, so the candidates differ; pairing is by search seed only).

## Predictions
M1 B's mean held-out exceeds A's by >= 0.02.   Refuted if the paired difference < 0.00, or < 0.01 with Wilcoxon p > 0.3.
M2 B's winner's-curse gap (selection - held-out) is not more than 30% larger than A's (a bigger space gives the argmax more to overfit).
   Refuted if B's gap is > 30% larger.
M3 No single run is worse in B by more than 0.05.   Refuted otherwise.
M4 B's worst run is not lower than A's worst run.   Refuted if lower.
(No prediction is made about which family wins: with 54 extra dimensions at 200 points, causal_cone_engineering may be diluted; the test is on the pooled pick.)

## OUTCOMES (sparse LHS, n=400, non_alcubierre_adm + causal_cone_engineering, seeds 1700-1723, 24 pairs; rep17_lhssparse_slots1_* vs rep17_lhssparse_multi_*)
Held-out: A (slots=1) mean 0.477 (min 0.387, median 0.475) -> B (slots = generator max) 0.245 (min -0.146, median 0.232). Paired diff -0.232,
95% bootstrap CI [-0.293, -0.170], Wilcoxon p<0.0001 (better 2, worse 22). Gap (selection - held-out) +0.048 -> +0.078 (+60%). Mean selection fitness
0.526 -> 0.323; n=200 checkpoint held-out 0.443 -> 0.175. Same runtime (41.1 vs 41.6 s/run).
M1 REFUTED: -0.232 < 0.00 (the refutation line was < 0.00).
M2 REFUTED: the gap is 60% larger (> 30%).
M3 REFUTED: worst single change -0.619 (threshold -0.05).
M4 REFUTED: worst run -0.146 vs A's 0.387.
Winner families A -> B: causal_cone_engineering 15 -> 6, non_alcubierre_adm 9 -> 18 (consistent with the prediction-free note that the 54 extra dimensions
may dilute causal_cone_engineering, but not tested separately).
Reading: representing every bump count the random generator can draw made sparse LHS clearly WORSE at equal budget in these two families, by a margin
far larger than any effect in findings 11-16. Plausible mechanisms, NOT tested here: the search objective penalizes energy and the best candidates have
few bumps, while slots=k admits up to 4k bumps (mean 2 per list at k=3 vs 0.5 at k=1), so a draw from the larger space is on average worse; and 200
points in +24/+54 more dimensions is a thinner design. Not wired into dispatch/CLI/API/UI; `slots` stays a library + experiment-script option.
Provenance note: the pre-registration, the `lhs_sparse_multi` method line, the tests and arm A's first 5 rows existed in the working tree before the
library implementation did (the prereg's "implemented" was untrue until `slots` was implemented later; `slots=1` bit-identity was then verified: sha256 of
every dimension list + 192 LHS candidates equal between old and new code). Arm A's 5 early rows used the same command and families as the rest.
