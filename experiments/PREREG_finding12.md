# Pre-registration and outcomes for finding 12 (experiments/README.md): replication of finding 11

Written in order: each block of hypotheses was written to this file *before* the run it describes; "OUTCOMES" blocks
are appended afterwards.

## Why this exists
Finding 11's end-to-end evidence (weighted + truncated selection grid) is ONE 24-seed block in which only 5 of 24 picks
changed (+0.030, p=0.043 uncorrected). HANDOFF §6(2) says: replicate on a fresh block before exposing/defaulting it.

## Design (written before running)
Random search, n=400, all supported families, FRESH search seeds 1100-1123, selection grid 27 pts seed 0, held-out judged
on the unchanged baseline 256-pt grid (seed 12345). Arm A = baseline selection grid, arm B = weighted_features +
truncate_bumps. Candidate streams are identical across arms (paired by seed). Same command as finding 11 apart from seeds.
Secondary: `lhs_sparse` (sparse LHS), search seeds 1100-1115 (16), same two arms (queued after the primary; stop if time runs out).

## Predictions
R1 (primary) B's mean held-out is higher than A's by >= 0.02 (paired).  Refuted if the paired mean difference is < 0.00,
   or if it is < 0.01 with Wilcoxon p > 0.3.
R2 B's winner's-curse gap (selection - held-out) is smaller than A's by >= 30%.  Refuted if the reduction is < 10%.
R3 B's worst run is not lower than A's worst run.  Refuted if it is lower.
R4 At least 3 of 24 picks change and at least 2/3 of the changed picks improve.  Refuted if fewer than 3 change
   (then finding 11 rested on luck of which seeds produced topology_like winners) or if most changed picks get worse.
R5 (safety) no single run gets worse by more than 0.05 in B.  Refuted otherwise.
S1 (secondary, sparse LHS) B is not worse than A: paired mean difference >= -0.02.  Refuted if < -0.02.
S2 (secondary) the sparse-LHS gain is smaller than the random gain (sparse LHS already has a safe floor).  Refuted if larger.

Decision rule (stated now): wire `weighted_features`/`truncate_bumps` into CLI/API/UI as a NEW opt-in grid mode only if
R1, R2, R3 and R5 are all supported; if R1 or R5 is refuted, do not wire it and record that finding 11 did not replicate.

## OUTCOMES, primary (random search, n=400, seeds 1100-1123, 24 paired seeds; rep_random_*_400_seeds1100-1123.jsonl)
Paired held-out: base mean 0.418 (min 0.038, median 0.422) -> new 0.436 (min 0.275, median 0.422); diff +0.017,
95% bootstrap CI [-0.008, +0.051], Wilcoxon p=0.273 (better 3, worse 1, same 20). Gap (selection - held-out) +0.048 -> +0.016 (-67%).
R1 NOT MET: +0.017 < the predicted >= +0.02. My stated refutation criteria (< 0.00, or < 0.01 with p > 0.3) were not met either, so it is
   inconclusive, not refuted: the interval includes 0 and includes the +0.030 seen in finding 11.
R2 SUPPORTED: gap down 67% (>= 30% predicted).
R3 SUPPORTED: worst run 0.038 -> 0.275.
R4 SUPPORTED: 4 of 24 picks changed (>= 3), 3 of the 4 improved (>= 2/3).
R5 REFUTED: seed 1122 got WORSE by 0.099 (> 0.05): base picked a dynamic_pulse (held-out 0.388); the weighted+truncated arm picked a
   causal_cone_engineering candidate with selection 0.406 / held-out 0.289. The variant removes some bad picks but can create others.
Changed picks: 1102 (proper_distance_shortcut 0.417/0.038 -> non_alcubierre_adm 0.334/0.275, +0.237), 1120 (topology_like 0.436/0.080 ->
   dynamic_pulse 0.346/0.348, +0.268), 1112 (+0.013), 1122 (-0.099).
Side facts: the baseline failure in seed 1102 is proper_distance_shortcut, not topology_like: the cheap-grid failure is NOT specific to
   the family that motivated finding 11. Winner families: dynamic_pulse 9 -> 8, topology_like 1 -> 0 (a replication of "no topology_like
   winners" in the new arm). n=200 held-out 0.391 -> 0.406 (not pre-registered). 47.0 vs 50.0 s/run (shared sandbox).
Pooled with finding 11's block (48 pairs, post hoc, NOT pre-registered): mean +0.024, CI [+0.004, +0.048], Wilcoxon p=0.028, better 8, worse 1.

DECISION (per the rule above): R5 is refuted -> do NOT wire weighted_features/truncate_bumps into the CLI/API/UI. They stay a library +
experiment-script option. Finding 11's end-to-end claim is "replicated in direction, smaller and not significant on its own, with one new
failure introduced"; the proxy results (grid error) stand.

## OUTCOMES, secondary (sparse LHS, n=400, seeds 1100-1115, 16 paired seeds; rep_lhssparse_*_400_seeds1100-1115.jsonl)
Held-out: base mean 0.457 (min 0.253) -> new 0.480 (min 0.384); paired diff +0.024, 95% CI [+0.003, +0.051], Wilcoxon p=0.046
(better 5, worse 1 where the "worse" is seed 1101, a change of order 1e-4); gap +0.078 -> +0.015 (-81%).
S1 SUPPORTED: B is not worse than A (>= -0.02): the change is +0.024.
S2 REFUTED: the sparse-LHS gain (+0.024, 16 seeds) is LARGER than the random-search gain (+0.017, 24 seeds), not smaller; the intervals overlap
   heavily, so this is "not smaller" rather than "larger".
These do not change the decision above (it was fixed on R1/R5 for the primary comparison), but they make a pre-registered, larger,
sparse-LHS-only replication (seeds 1400+) the natural next test: sparse LHS has the safest floor and the weighted/truncated grid
improved its worst run 0.253 -> 0.384 here.
