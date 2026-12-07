# Pre-registration and outcomes for finding 14: per-candidate selection seed

Written in order; each block was written to this file *before* the run it describes; "OUTCOMES" blocks are appended afterwards.

## Reasoning that motivates the test (from data already in hand, written before running)
Finding 11: with a fixed selection seed the cheap grid's error is SHARED across candidates (SD over seeds of the family-level median
ratio 0.48 > SD across candidates within one seed 0.39). A single seed, fixed or drawn fresh per run, is one draw from that shared
component, so a per-RUN seed policy cannot reduce within-run bias; it only changes which realization a run sees. The one seed policy
that can change the structure is a PER-CANDIDATE seed (derived deterministically from the candidate's parameters): the error then
becomes independent noise per candidate instead of a shared offset. Cost: neighbouring candidates get unrelated noise, which removes
the common-random-numbers benefit for hill climbing (evolve) -- so this test covers random and sparse-LHS search only.

## Design
Random search, n=400, all supported families, FRESH search seeds 1500-1523 (24), selection grid 27 pts. Arm A = fixed seed 0 (baseline,
re-run on these seeds); Arm B = `ImportanceGridSpec(seed=0, seed_per_candidate=True)`. Held-out: unchanged baseline 256-pt grid, seed
12345. Paired by search seed (identical candidate streams).

## Predictions
P1 B's mean held-out is higher than A's by >= 0.02.    Refuted if the paired mean difference < 0.00, or < 0.01 with Wilcoxon p > 0.3.
P2 B's winner's-curse gap (selection - held-out) is NOT reduced by >= 30%; i.e. independent noise is still selected by an argmax, so the
   gap stays within 30% of A's (a per-candidate seed removes the shared bias, not the winner's curse).   Refuted if the gap falls by >= 30%.
P3 No single run gets worse by more than 0.05 in B.    Refuted otherwise.
P4 The family mix of winners changes (shared bias no longer favours the family with the most under-estimated energy): the number of
   `topology_like` + `dynamic_pulse` winners differs between arms.    Refuted if identical.

## OUTCOMES (random search, n=400, seeds 1500-1523, 24 paired seeds; rep14_random_fixedseed_* vs rep14_random_percandseed_*)
Held-out: fixed seed 0 mean 0.429 (min 0.284, median 0.432) -> per-candidate seed 0.429 (min 0.339, median 0.429). Paired diff +0.001, 95% bootstrap
CI [-0.017, +0.016], Wilcoxon p=0.779 (better 5, worse 3, same 16). Gap (selection - held-out) +0.019 -> +0.014 (-26%).
P1 REFUTED: +0.001 < 0.01 with p=0.78 > 0.3 (my stated criterion).
P2 SUPPORTED: the gap fell by 26%, i.e. NOT by >= 30% (close to the threshold): independent per-candidate noise is still picked by an argmax.
P3 REFUTED: seed 1523 got WORSE by 0.151 (proper_distance_shortcut 0.559/0.492 -> modified_gravity_sandbox 0.527/0.341); next worst -0.031.
P4 REFUTED: topology_like + dynamic_pulse winners 9 vs 9 (identical). Other families did shift (modified_gravity_sandbox 3 -> 5,
   proper_distance_shortcut 7 -> 6, non_alcubierre_adm 4 -> 3), which is not what P4 predicted.
Changed picks (diff): 1502 -0.016, 1504 +0.073, 1506 +0.002, 1508 +0.031, 1510 +0.008, 1512 +0.103, 1515 -0.031, 1523 -0.151.
Reading: a per-candidate seed relocates the picks (5 better, 3 worse, one large regression) without helping on average. LIMIT: this block had little
winner's curse to remove (fixed-seed gap only +0.019, worst run 0.284), so power is low; the result does not show that shared error is harmless,
only that decorrelating it does not help. Not wired anywhere: `seed_per_candidate` stays a library + experiment-script option.
Process note: the fixed-seed arm was briefly written by two concurrent workers (my duplicate launch); the 11 overlapping rows were bit-identical
(0 disagreements) and the file was deduplicated by seed before analysis.
