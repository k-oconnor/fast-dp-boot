# fast-dp-boot coverage and throughput benchmarks: progress summary

**Status:** the broader coverage and throughput benchmark task is complete and ready
for review. Full report:
[FINAL_BENCHMARK_REPORT.md](FINAL_BENCHMARK_REPORT.md).

## What was completed

1. **Baseline.** The 1,000-trial matched coverage benchmark reproduces
   `matched_coverage.json` byte for byte: deconvolution coverage 89.5%.
2. **Coverage sweeps** on a clipped normal distribution:
   - privacy level μ (3 levels);
   - replicate count B (5 levels × 2 μ);
   - sample size n (3 × 3 × 2).
3. **Cross-distribution validation** on clipped normal, Bernoulli(0.4) and
   Beta(2, 5) data, with a new seed.
4. **A held-out test of a parameter-selection rule.**
   - Candidate rules were fitted on the existing results.
   - They were frozen with a hash, together with every prediction, before any
     new data were generated.
   - They were then tested on 79 untested configurations: B varied at fixed μ,
     μ varied at fixed B, three distributions, a new seed, and extra trials where
     the result was ambiguous.
5. **Dedicated throughput, scaling and memory benchmarks**:
   - n up to 100,000 and B up to 1,000;
   - continuous and discrete data;
   - NumPy and Rust samplers;
   - BLAS-thread and process scaling.

   The primary measurements come from a new isolated native arm64 environment.
   The existing Rosetta environment was kept for comparison.
6. **A fixed-noise diagnostic** of the B sweep at μ = 0.3, n = 2,000
   ([FIXED_NOISE_RESULTS.md](FIXED_NOISE_RESULTS.md)).

**Volume.** 243,000 coverage trials were run, of which **234,000 are distinct**
across **144 distinct (distribution, n, B, μ) configurations**. The rest are
exact replays used as reproducibility checks. Throughput adds 7,200 timed
inferences plus memory, thread and process runs.

## Main findings

- **What predicts coverage.** Coverage depends on the noise ratio
  r = 1.125·√B/(√n·μ·σₓ) **and** on B.
  - At fixed (B, r), changing μ moved width inflation by at most 0.012, even at
    n=37.
  - At fixed μ and r, going from B=50 to B=800 cut it from 1.54 to 1.11
    (at r ≈ 1.9).
  - An exploratory refit points to the deconvolution's fixed penalty, whose
    relative weight falls as 1/B, as the main cause.
- **Why more replicates widened intervals.** At fixed μ the calibrated
  per-replicate noise SD grows as √B: 1.38, 2.76 and 6.16 times the sampling SE
  at B = 50, 200 and 1,000. Holding it at the B = 200 value on the same draws,
  width fell 34% from B = 50 to B = 1,000 (coverage 99.7% → 97.3%), instead of
  rising 117% (95.0% → 100%). This is a diagnostic, since privacy is not matched
  across B in the fixed-noise cells.
- **Held-out performance.**
  - The frozen two-variable model predicted width inflation with RMSE 0.020
    (r-only model: 0.109) and coverage with RMSE 1.1 points.
  - As a rule, "predicted coverage ≤ 92%" classified **69 of 70** resolved cells
    correctly, against 64 for the universal r ≤ 1.3 rule and 63 for a
    B-dependent step threshold.
  - No rule accepted an overly conservative configuration.
- **Exceptions.**
  - The coverage predictions are good but not exact: residuals are 1.4× the
    binomial noise.
  - At large B and small r, intervals undercover by 1–3 points (87–88%).
- **Throughput** (Apple M4 Pro, native arm64, one core).
  - **Speed.** A full inference takes 4–8 ms for discrete data and for continuous
    data up to about 10⁶ bootstrap draws. The heaviest tested case (continuous,
    n=100,000, B=1,000) takes 261 ms, about 98% of it sampling.
  - **Parallelism.** Extra BLAS threads do not help. Independent processes scale
    7.4× on 8 cores.
  - **Memory.** Not a constraint: sampling scratch is capped at 32 MiB and process
    RSS stays at or below 170 MiB.
  - **Rust.** The optional Rust sampler is **up to 1.9× slower than NumPy on
    arm64**. The earlier Windows/x86 run found the reverse (2.2× faster), so the
    faster backend depends on the platform.
  - **Rosetta.** It costs about 1.3× compared with native arm64.

## Practical implications for fast-dp-boot

- **Plan with both r and B.** Predicted coverage stays at or below 92% when
  r ≤ 0.96, 1.15, 1.35, 1.55 and 1.77 for B = 50, 100, 200, 400 and 800. For
  example, at μ=1 and σₓ=0.43 that means n ≥ 374–1,741.
- **Do not raise B to fix overcoverage.** At fixed n and μ it makes coverage more
  conservative.
- **Simulation studies should be parallelized across single-threaded
  processes.** Cloud compute helps large trial grids, not single inferences.
- **Keep NumPy as the default sampler.** It is the default today, and Rust's
  advantage depends on the platform.

## Limitations

- Synthetic data only, with the reference estimator, alpha = .1 and the paper's
  asymptotic calibration. These are neither privacy nor coverage guarantees.
- The rules are empirical and specific to the estimator's current penalty and
  spline settings.
- The penalty mechanism is exploratory: one seed, not pre-registered.
- Throughput was measured on one laptop. It is not a speedup claim against R.

## Recommended next steps

1. Review the design and the frozen-rule protocol.
2. Run a focused test of the large-B, small-r undercoverage, and evaluate a
   B-scaled or data-driven penalty as a possible estimator improvement.
3. Investigate the Rust sampler's arm64 slowdown (RNG choice, SIMD) before making
   any backend recommendation in the README.
4. Repeat a subset on Linux x86 or cloud hardware to check the throughput
   conclusions across platforms.

**Key paths:**

- `benchmarks/FINAL_BENCHMARK_REPORT.md`
- `benchmarks/coverage_rules_frozen.json`
- `benchmarks/coverage_heldout.json`
- `benchmarks/throughput_native.json`
- `benchmarks/FIXED_NOISE_RESULTS.md` and `benchmarks/coverage_fixed_noise.json`
- figures: `benchmarks/figures/heldout_*.png` and `throughput_*.png`
