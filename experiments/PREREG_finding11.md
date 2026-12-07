# Pre-registration and outcomes for finding 11 (experiments/README.md)

Written in order: each block of hypotheses was written to this file *before* the run it describes; the
"OUTCOMES" blocks were appended afterwards. Nothing was edited retrospectively except that this header was added.

# Pre-registration — why did the 27-pt importance grid miss seed-603's topology_like energy?
(written BEFORE any replay/diagnostic run; replay of random seed 603, n=400, families=supported_families)

Setup: take the winner (best selection score) of random/seed 603 at n=400, expected topology_like,
selection 0.389 / held-out -0.072 (grid seeds 0 and 12345; 27 vs 256 points; half_extent 3).
Reference ("converged") value: same candidate on a 8192-point importance grid and a 33^3 uniform grid over
the same box restricted/compared on negative_energy_integral and nec_violation_integral.

H1  sampling_features INCOMPLETE (declared features miss where the energy is).
    Predict: <50% of the converged negative-energy mass lies within 2*width of any declared feature centre.
    Refuted if: >=80% of that mass lies within 2*width of a declared feature.
H2  VARIANCE, not a declaration bug: the energy is in declared features but sits in a thin/peaky region that
    ~4 feature points rarely hit.
    Predict: over 40 different seeds of the 27-pt grid, the negE estimate has CV>1 and median < 50% of converged.
    Refuted if: median of 27-pt estimates is within 30% of converged (seed 0 was then an unlucky draw only).
H3  PROPOSAL MISMATCH: Gaussian proposal (std = width) puts few points where the integrand lives.
    Predict: the integrand-weighted radius from the spatial centre is <0.5*width or >2*width
    (i.e. outside where a Gaussian proposal puts most of its mass), OR proposal/integrand density ratio varies >100x.
    Refuted if: integrand-weighted radius is in [0.5,2]*width and ratio varies <10x.
H4  The 0.46 drop is mostly the negative-energy / NEC terms of aggregate_fitness (>=70% of the drop), not
    habitable-volume, tidal(origin), horizon or FTL.
    Refuted if: those two terms explain <50%.

---- OUTCOMES of H1-H4 (observed; replay reproduced selection 0.388857 / held-out -0.071604 exactly) ----
Winner: no shift bumps, 1 lapse bump (amp 0.029, w 2.40, centre (1.87,-0.58,0.20)), spatial bump w 0.95 at (0.48,-0.59,-0.70).
H4 SUPPORTED: negE + NEC terms explain 0.2563 + 0.2042 = 0.4605 = 100% of the drop (ftl/tidal/hab/horizon: 0).
H1 REFUTED: 100.0% of the negE mass (4096-pt estimate 3.56) lies within 2w of the spatial feature; integrand-weighted
   radius 0.73 w. The family's spatial-metric bump IS declared; nothing is missing there.
H2 REFUTED: 27-pt grids on 60 other seeds: median negE 3.88 (converged ~3.56), CV 0.35, only 1/60 below 0.5*conv, 0/60
   below 0.3*conv. Seed 0 gave 0.755 = 0.21*conv. n=125: CV 0.15.
H3: see ratio line printed alongside.

---- NEW hypotheses, written BEFORE the next run (population-level test on fresh candidates) ----
Candidates: 120 topology_like draws, rng seeds 800..; reference = mean negE over 8 fresh 256-pt grids (seeds 9000+).
Estimators compared: 27-pt grid with selection seed 0 vs 27-pt grids with seeds 1..40 (same candidates).
Ratio = estimate / reference.
H5  (seed-0 systematic bias) the fixed selection seed makes 27-pt estimates of topology_like negE biased low.
    Predict: median ratio(seed 0) < 0.7 while median ratio(other seeds pooled) in [0.85,1.2].
    Refuted if: median ratio(seed 0) in [0.8,1.25].
H6  (winner's-curse tail) seed-603 is an ordinary tail event of an unbiased-but-noisy estimator.
    Predict: P(ratio<0.25) under seed 0 is NOT larger than pooled other seeds (Fisher two-sided p>0.05), and
    with >=100 topology_like candidates at least one seed-0 ratio <0.30 is expected (rate >= 1%).
    Refuted if: seed-0 rate of ratio<0.25 is >= 3x the other-seed rate with p<0.05.
H7  (selection amplifies noise) among a pool shaped like random search (50 topology_like), choosing the best-fitness
    candidate on the 27-pt grid yields mean held-out drop (selection - held-out) > 0.10, much larger than the
    mean per-candidate drop (|< 0.03|); i.e. the failure is best-of-N selection on noise.
    Refuted if: best-of-50 drop is < 2x the pool-average per-candidate drop.

---- OUTCOMES of H5-H7 (120 topology_like candidates, rng seed 800; experiments/results/grid_noise_topology_like_seed800.jsonl) ----
H5 SUPPORTED: median ratio(seed 0)=0.384 (<0.7 predicted); other seeds pooled median 0.889 (predicted [0.85,1.2]); 87/120 candidates <0.5.
H6 prediction REFUTED (the "refute" threshold of >=3x was not met: 2.0x): P(ratio<0.25) seed0 12.5% vs others 6.3%, Fisher p=0.013.
H7 REFUTED, and my sub-prediction was off by 10x: best-of-50 drop is 1.1x the pool-average drop; the pool-average
   (typical candidate) drop is +0.289 (SD 0.137), not <0.03. The failure is a family-wide overestimate, not best-of-N.
H3 INCONCLUSIVE: mass-weighted proposal/|rho| ratio p95/p5 = 22 (between my <10x and >100x criteria).
Exploratory (post hoc): per-seed family-median ratio over seeds 1..40: p10 0.48, median 0.84, p90 1.54, max 2.42; seed 0
  is rank 2 of 41 lowest. SD across seeds of family median 0.48 > SD across candidates within a seed 0.39: the fixed seed
  makes the error shared (a frozen quadrature rule), not independent noise. By feature count seed-0 median ratio:
  k=2: 0.25, k=3: 0.36, k=4: 0.40, k=5: 0.48 (k=1: 0.70).
  Side facts: only 19/27 points are evaluated for the 603 winner (lapse bump width 2.4 at x=1.9 puts much of its proposal
  outside the +-3 box and out-of-box draws are dropped); its lapse bump (amp 0.029) takes 37.5% of the draws while a
  static lapse bump with zero shift cannot change rho.

---- NEW pre-registration: two OPT-IN estimator variants, tested on FRESH candidates (written before building/measuring) ----
Pool: 60 candidates = 15 each of topology_like, non_alcubierre_adm, proper_distance_shortcut, causal_cone_engineering,
      rng seeds 900, 901, 902, 903 (one stream per family).  n=27 everywhere.  Reference fitness per candidate = mean
      aggregate_fitness over 4 baseline 256-pt grids (seeds 9000-9003).  Error e = fit27 - fit_ref (signed).
Variants: V0 baseline; V1 importance-weighted features (pi_k = 0.7*proxy-share + 0.3*equal-share; proxy: shift A^2/w^2,
      lapse A/w^2, spatial ||L0-I||_F / w^2); V2 truncated-to-box Gaussian bump proposals (no out-of-box waste; shells unchanged);
      V3 = V1+V2.
Metrics (seeds 1..20 = "random seeds"; seed 0 = the real selection seed):
      M1 RMS(e) over candidates x seeds 1..20.   M2 SD over seeds 1..20 of the candidate-mean of e (the shared component).
      M3 mean(e) at seed 0 (bias at the real selection seed).
P-W : V1 lowers M1 by >=15% on topology_like and is not >10% worse on the other three families.
      Refuted if M1 on topology_like falls <5%, or any other family gets >10% worse.
P-T : V2 lowers pooled M1 by >=10%.  Refuted if <3%.
P-S : V3 lowers pooled M2 by >=25% vs V0.  Refuted if <10%.
P-0 : |M3| is smaller under V3 than V0 on topology_like (seed 0 stops being unusually bad).  Refuted otherwise.
Decision: only a variant that meets its prediction is considered for the library, and only as an opt-in (default stays bit-identical).

---- OUTCOMES of the V0-V3 proxy comparison (60 fresh candidates, seeds 900-903, n=27; scratch/variants_900.jsonl) ----
P-W SUPPORTED: V1 M1 on topology_like -48.5%; others: causal_cone +2.0%, non_alcubierre_adm -14.5%, proper_distance_shortcut -38.9%.
P-T SUPPORTED: V2 pooled M1 -16.5%.   P-S SUPPORTED: V3 pooled M2 -53.6%.   P-0 SUPPORTED: |M3| topology_like 0.229 -> 0.166.
Caveats: 15 candidates/family; errors are fitness errors vs a 256-pt baseline reference (ref SD median 0.020); fitness error is
  POSITIVE on average for all variants (V0 bias +0.044 over seeds 1..20, V3 +0.022): consistent with Jensen's inequality
  (fitness = -0.25*log1p(negE...) is convex in a right-skewed estimate), not a bug. V3 still has +0.166 error at seed 0
  on topology_like: variance reduction, not elimination.

---- END-TO-END pre-registration (written before running): does the selection grid change what random search picks? ----
Design: random search n=400, all supported families (same as experiments/results/allfamilies_*), seeds 800-823 (FRESH),
  selection grid 27 pts seed 0 baseline (arm A) vs weighted+truncated (arm B). Candidate streams are identical across arms
  (random stream does not depend on the grid), so arms are PAIRED by seed. Held-out judging: baseline 256-pt grid, seed 12345.
E1  B has higher mean held-out than A by >= 0.02.   Refuted if mean diff < 0.00 or Wilcoxon p>0.3 with diff <0.01.
E2  B's selection-minus-held-out gap (winner's curse) is smaller than A's by >= 30%.   Refuted if reduction < 10%.
E3  B's worst held-out run is above A's worst (A's floor is the known failure mode).   Refuted otherwise.
Test: paired Wilcoxon on held-out at n=400 (24 pairs) + bootstrap CI of the paired mean difference.

---- OUTCOMES of the end-to-end test (random n=400, seeds 800-823, paired; selgrid_*_400_seeds800-823.jsonl) ----
E1 SUPPORTED: held-out mean base +0.432 -> new +0.462; paired diff +0.030, 95% bootstrap CI [+0.003,+0.067], Wilcoxon p=0.043 (better 5, worse 0, same 19).
E2 SUPPORTED: winner's-curse gap (selection - held-out) +0.036 -> +0.004 (-88%).
E3 SUPPORTED: worst held-out +0.039 -> +0.313.
Caveats: only 5/24 picks changed (806, 810, 811, 817, 823); the gain is concentrated in the two topology_like failures
  (806: held-out 0.039 -> 0.366, 817: 0.119 -> 0.356); no multiplicity correction (single pre-registered test, one
  primary outcome); the arm-B winners are NOT the baseline winners' families (dynamic_pulse 6 -> 9, topology_like 2 -> 0),
  so part of the effect is the selection grid being fairer to other families, not just removing noise. Cost: 47.3 vs 43.9 s/run
  (sandbox timing, confounded; arm B also evaluates 27 rather than ~19 points per candidate). Non-pre-registered:
  n=200 held-out 0.381 -> 0.388.
Bug found in my own tooling while analysing: `paired` initially reported "identical pick 0/24" (compared selection scores, which
  differ between grids by design); fixed to compare held-out (19/24 same).
