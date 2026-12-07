# Pre-registration and outcomes for finding 18: the FTL term and the "static" observer (audit)

Written in order; each block was written to this file *before* the run it describes; "OUTCOMES" blocks are appended afterwards.

## Part A (FTL signal): exploratory first, then committed
While reading `physics/ftl.py` I saw that the default `coordinate_travel_time = ref_time / v_char` makes `ftl_ratio = v_char` by construction. I
checked this with an ad-hoc script (40 random candidates per family, seed 2024, 27-point grid) BEFORE writing this file, so Part A is
exploratory; `experiments/observer_and_ftl_audit.py` re-runs it deterministically with a larger budget (125 points) and commits the output.
Observed in the ad-hoc run: for every candidate whose assumed path is timelike, effective_ftl_ratio == |characteristic_velocity| to 1e-16 in all
families; no family except alcubierre_benchmark produced a ratio > 1.001; matter_first was 100% non-timelike; causal_cone_engineering 50%.

## Part B (observer): pre-registered before the run
Background (verified before this file, tests/test_eulerian_density.py): the pipeline's `energy_density_static` uses the eigenvector of the
coordinate-basis metric matrix as 'static' observer; the Eulerian (slice-normal) observer's density reproduces Alcubierre's closed form (autodiff to
machine precision) and the static one is 1.29x larger for the Alcubierre benchmark. Question: does that change candidate rankings?
Design: 40 random candidates per family (rng seed 2024, all supported families incl. alcubierre_benchmark), 125-point importance grid, seed 0, auto
backend; compare negative_energy_integral (static, used by the fitness) with eulerian_negative_energy_integral, per candidate.
O1 Pooled Spearman rank correlation between the two integrals (candidates with both > 0) is >= 0.7 (rankings mostly preserved).  Refuted if < 0.5.
O2 In most families (>= 5 of 8 with data) the median static/Eulerian ratio is > 1.  Refuted if <= 3 of those families.
O3 At least one family has candidates whose Eulerian integral is zero while the static one is positive, or the reverse (the observers can disagree
   about whether there is negative energy at all).  Refuted if no such candidate exists.

## OUTCOMES (experiments/results/observer_and_ftl_audit_seed2024.txt; 40 candidates per family, 125-point grid, 317 candidates with both integrals > 0)
Part A (reproduced deterministically): for timelike candidates |effective_ftl_ratio - |characteristic_velocity|| <= 2.8e-16 in every family. Only
alcubierre_benchmark has ratios above 1.001 (max 4.878); every other family's maximum is <= 1.000 (non_alcubierre_adm 0.441, dynamic_pulse 0.569,
causal_cone_engineering 0.838). Share of candidates with a timelike assumed path: alcubierre 1.00, non_alcubierre_adm 0.97, matter_first 0.00,
causal_cone_engineering 0.50, proper_distance_shortcut 0.82, dynamic_pulse 1.00, topology_like 0.80, modified_gravity_sandbox 0.95.
=> the FTL term of the fitness is the DECLARED velocity (or 0), not a measured geometric advantage, and no sampled family except the Alcubierre
benchmark ever declares a velocity above c. A candidate with no shift declares exactly 1.0 and so earns the baseline log(2) term for free.
Part B:
O1 SUPPORTED: pooled Spearman(static, Eulerian) = 0.989 (>= 0.7): candidate rankings by the two integrals are almost identical.
O2 REFUTED: the median static/Eulerian ratio is > 1 in only 1 of 8 families (alcubierre_benchmark 1.480). It is ~1.00 in non_alcubierre_adm (0.990),
   matter_first (1.000), proper_distance_shortcut (0.996), topology_like (1.000), modified_gravity_sandbox (0.987), and BELOW 1 in causal_cone_engineering
   (0.825) and dynamic_pulse (0.570): for dynamic_pulse (the top-ranked family of findings 9-14) the fitness's energy term under-counts the Eulerian
   negative energy by ~43% (median).
O3 REFUTED: there is no candidate for which exactly one observer sees negative energy (0 of 317 + the rest).
Reading: the observer choice matters a lot for strong-shift candidates (Alcubierre 1.48x, dynamic_pulse 0.57x) and almost not at all for the weak-shift
random candidates that dominate the searches, which is why the rankings agree (0.989). The earlier findings about search methods are unaffected; absolute
energies, and any cross-family comparison involving dynamic_pulse or alcubierre_benchmark, should use the Eulerian integral.
