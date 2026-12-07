# Pre-registration: does dynamic_pulse's best region sit on its range boundary? (HANDOFF §6 item 5)

The handoff claims dynamic_pulse's ceiling "sits on the boundary" of the generator ranges (amplitude in [-0.8, 0.8],
spatial_width in [1, 3], t_width in [0.5, 3]). This was not checked against data. Written BEFORE running.

Step 1 (observational, this file): 3000 random dynamic_pulse candidates (rng seed 1300), fitness on the 27-pt selection grid
(seed 0). Top 5% by fitness (150). For each parameter, the fraction of the top 5% lying in the outer 10% of the range at either
end ("edge decile"); chance is 10%.
  D1 (claim true) at least one parameter has >= 20% of the top 5% in its edge decile (2x chance).
     Refuted (claim not supported by this data) if every parameter is within [5%, 15%].
  D2 the effect is not an artefact of the cheap grid: repeating the top-5% test using a 256-pt grid (seed 777) on the SAME
     top 150 gives the same sign (fraction in edge decile within 10 points of step 1) for the parameter that satisfies D1.
Step 2 (only if D1 holds): a widened-range arm (experiment-only generator: |amp| up to 1.6, widths up to 5) vs the production
range, random search over dynamic_pulse only, n=200, search seeds 1300-1311, paired; widening helps if mean held-out rises
by >= 0.02 (refuted if <= 0). Step 2 is NOT run unless D1 holds.

## OUTCOMES (experiments/results/dynamic_pulse_range_check_seed1300.txt, dynamic_pulse_amplitude_check_seed1301.txt)
ERROR IN THIS PRE-REGISTRATION: "chance is 10%" was wrong. "Outer 10% at either end" is 20% under a uniform range (the all-candidates
column shows 0.196 / 0.205 / 0.196). So D1's threshold (>= 20%) is met by chance alone and its refutation band ([5%,15%] for every
parameter) could never be satisfied: D1 as written was uninformative. Re-read against the correct 0.20 baseline:
  amplitude      top 5% in edge decile 0.707 (3.5x chance); after re-ranking the top half on the 256-pt grid 0.933
  spatial_width  0.320 (1.6x); 256-pt re-rank 0.293
  t_width        0.180 (chance); 256-pt re-rank 0.173
So the handoff's claim ("the ceiling sits on the boundary") is TRUE for amplitude (strongly), weakly for spatial_width, and false for
t_width. D2's literal criterion (within 10 points of step 1) was not met for amplitude, but the difference is in the direction of
*stronger* enrichment on the larger grid, so the effect is not a cheap-grid artefact (mean top-5% amplitude -0.52: mostly the -0.8 end).
Why (250 random candidates, seed 1301): |amplitude| correlates with effective_ftl_ratio (Spearman +0.575) and fitness (+0.371), and the
negative-energy fitness term for dynamic_pulse only spans 0.000-0.009 while the FTL term spans 0.000-0.531. The boundary behaviour is the
reward structure (FTL reward grows with amplitude; almost no energy penalty at this weighting), not a discovery.
DECISION: Step 2 (widened-range arm) is NOT run. A wider range would raise fitness by construction, so a held-out gain would say nothing
about better physics. Consequence worth knowing: dynamic_pulse's strong ranking in cross-family comparisons (6/24 and 9/24 wins in the two
baseline random-search blocks, seeds 800-823 and 1100-1123; 9 and 8 with the weighted/truncated grid) reflects the range chosen and the FTL-heavy weights, not that it is the best family.
