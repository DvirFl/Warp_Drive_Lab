# Pre-registration and outcomes for finding 13: sparse-LHS-only replication of the weighted + truncated selection grid

Written in order: each block was written to this file *before* the run it describes; "OUTCOMES" blocks are appended afterwards.

## Context (written before running)
Finding 12's random-search replication did not meet its own bar (+0.017 vs >= +0.02, one run 0.099 worse), so by the rule written
there the variants were not wired. The user then instructed that they be wired anyway into the CLI/API/UI as a NEW opt-in grid mode
(the meaning of `importance` is unchanged). This replication tests the arm that looked best (sparse LHS: +0.024, worst run 0.253 -> 0.384,
16 seeds). Because wiring is no longer gated on this result, the rule below governs only the WORDING of the help text / docs:
if T1 and T4 both hold, the mode is described as "recommended with --sampler lhs --sparse"; if either is refuted, it is described as
"experimental: did not replicate for sparse LHS".

## Design
`lhs_sparse` (sparse Latin hypercube), n=400, all supported families, FRESH search seeds 1400-1431 (32), selection grid 27 pts seed 0,
held-out judged on the unchanged baseline 256-pt grid (seed 12345). Arm A = baseline selection grid, arm B = weighted_features +
truncate_bumps. Candidate streams identical across arms (paired). Same command as finding 12 apart from seeds and method.

## Predictions
T1 B's mean held-out exceeds A's by >= 0.02 (paired).   Refuted if the paired mean difference < 0.00, or < 0.01 with Wilcoxon p > 0.3.
T2 B's winner's-curse gap (selection - held-out) is smaller than A's by >= 30%.   Refuted if the reduction is < 10%.
T3 B's worst run is not lower than A's worst run.   Refuted if lower.
T4 (safety) no single run gets worse by more than 0.05 in B.   Refuted otherwise.
T5 at least 3 of 32 picks change and at least 2/3 of the changed picks improve.   Refuted if fewer than 3 change or most get worse.

## OUTCOMES (sparse LHS, n=400, seeds 1400-1431, 32 paired seeds; rep13_lhssparse_*_400_seeds1400-1431.jsonl)
Held-out: base mean 0.455 (min 0.315, median 0.459) -> new 0.471 (min 0.388, median 0.464). Paired diff +0.016, 95% bootstrap CI
[+0.006, +0.029], Wilcoxon p=0.009 (better 9, worse 1, same 22). Gap (selection - held-out) +0.053 -> +0.006 (-89%).
T1 NOT MET: +0.016 < the predicted >= +0.02. It is not "refuted" either by my stated criteria (< 0.00, or < 0.01 with p > 0.3): the effect is
   positive and significant on its own, just smaller than the bar I set.
T2 SUPPORTED: gap down 89%.   T3 SUPPORTED: worst run 0.315 -> 0.388.
T4 SUPPORTED: worst single change -0.013 (threshold -0.05).
T5 SUPPORTED: 10 of 32 picks changed (>= 3), 9 of the 10 improved.
Changed picks (diff): 1400 +0.055, 1405 -0.013, 1406 +0.009, 1412 +0.097, 1415 +0.032, 1418 +0.030, 1420 +0.034, 1424 +0.082, 1426 +0.099, 1431 +0.100.
Winner families (base -> new): modified_gravity_sandbox 13 -> 10, causal_cone_engineering 6 -> 8, dynamic_pulse 2 -> 3, non_alcubierre_adm 7 -> 7,
   proper_distance_shortcut 4 -> 4. n=200 held-out 0.399 -> 0.425 (not pre-registered).
Pooled with finding 12's sparse-LHS arm (seeds 1100-1115; 48 pairs, post hoc, NOT pre-registered): mean +0.019, 95% CI [+0.009, +0.031],
   Wilcoxon p=0.0009, better 14, worse 2 (largest regression -0.013).

WORDING RULE: my rule covered "T1 and T4 hold" and "either refuted", not "T1 not met, T4 holds". Conservative reading applied: the mode keeps
the EXPERIMENTAL label (it was wired on the user's instruction, against finding 12's rule), and the warning text states the evidence as it is:
a small, significant held-out gain for sparse-LHS search with no meaningful regression, versus a not-significant gain with one 0.099 regression
for random search.

## ADDENDUM, written before running: does the variant still help at the CLI/UI default selection seed (1729)?
The CLI/UI `importance` grids use seed None -> settings.random_seed = 1729; every experiment used seed 0. Using the 60 fresh candidates of
finding 11's proxy test (rng seeds 900-903, stored reference fitness in grid_variants_seeds900-903.jsonl) and the SAME definition of error
(fit27 - fit_ref, FTL skipped), compare V0 (baseline) and V3 (weighted + truncated) at selection seed 1729 only.
C1 V3's RMS error at seed 1729 is lower than V0's by >= 15% (pooled over the 60).   Refuted if the reduction is < 5%.
C2 V3's mean signed error at seed 1729 is closer to 0 than V0's.                    Refuted otherwise.
(One seed is one draw of the shared component, so this is weak evidence either way; a failure of C1 would mean the seed-0 evidence does not
transfer to the default seed.)

ADDENDUM OUTCOME (results/check_default_seed_1729.txt, 60 candidates, selection seed 1729): V0 RMS error 0.2143, mean signed error +0.1345;
V3 RMS 0.0968, mean +0.0505. C1 SUPPORTED (RMS -54.8%, bar -15%); C2 SUPPORTED (|mean error| 0.1345 -> 0.0505). So the proxy evidence transfers to
the CLI/UI default seed. Side fact: the BASELINE grid at the default seed is itself biased high (+0.13 mean fitness error on these candidates),
as seed 0 was. One seed is one draw of the shared component; this is weak evidence, not a seed-policy result.
