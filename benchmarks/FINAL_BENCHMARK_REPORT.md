# Coverage and throughput benchmarks for fast-dp-boot: final report

This report brings together all of the coverage and throughput work done for the broader
benchmark task. It covers:

- the baseline reproduction;
- four coverage sweeps;
- a held-out test of a parameter-selection rule;
- dedicated throughput, scaling and memory measurements.

Detailed reports for the earlier stages remain in place, and each section links
to them.

**Scope that applies throughout.**

- All coverage numbers are Monte Carlo estimates on synthetic data. They use the
  *reference* deconvolution estimator, nominal 90% intervals (alpha = .1) and
  the paper's **asymptotic** privacy calibration: sensitivity 1/n and noise sd
  σ = 1.125·√B/(n·μ), which uses the authors' rounded multiplier.
- None of this is a finite-sample privacy guarantee or a coverage guarantee.
- Thresholds and fitted exponents are empirical descriptions of this estimator.
  They are not derived bounds.

## 1. Executive summary

- **The baseline reproduces exactly.** Rerunning the 1,000-trial benchmark
  reproduces `matched_coverage.json` byte for byte (deconvolution 89.5%,
  asymptotic 97.6% at n=2000, B=200, μ=1). I rechecked this at the end of this work.
- **What drives coverage.** Deconvolution coverage depends on the noise ratio
  **r = 1.125·√B/(√n·μ·σₓ)** *and* on B. Of the two, only the r part is fixed by
  the mathematics.
  - With μ, n and σₓ changed so that r stays fixed, width inflation moved by at
    most 0.012, even at n = 37.
  - With μ held fixed and B raised from 50 to 800 at the same r, width inflation
    fell monotonically, e.g. 1.54 → 1.11 at r ≈ 1.9.
  - An exploratory refit points to the estimator's fixed spline penalty, whose
    weight relative to the likelihood scales as 1/B, as the main cause.
- **A two-variable model predicts held-out results well.** It was frozen before
  any held-out data existed, then tested on 79 untested configurations
  (157,000 trials, new seed, three distributions).
  - It predicted width inflation with RMSE 0.020, against 0.109 for an r-only
    model, and coverage with RMSE 1.1 points.
  - As a decision rule it classified 69 of 70 resolved cells correctly, against
    64 for the universal r ≤ 1.3 rule and 63 for a B-dependent step threshold.
  - No rule accepted a configuration that turned out more than 2 points
    conservative.
- **Limits of the rules.** They are not exact: coverage residuals are about 1.4
  times binomial noise. At large B and small r, deconvolution intervals
  undercover by 1–3 points.
- **Throughput.** On an Apple M4 Pro with native arm64 Python, one end-to-end
  inference takes **4–7 ms** for most settings.
  - Continuous data at large n·B is the exception: 261 ms at n=100,000,
    B=1,000. There, sampling is over 90% of the time.
  - The deconvolution fit is a near-constant 4–5 ms.
  - Extra BLAS threads give no speedup; independent processes scale almost
    linearly.
  - Memory is not a constraint up to n=100,000, B=1,000: NumPy sampling scratch
    is capped at 32 MiB and peak process RSS is at most 170 MiB.
- **Rust is slower on this machine.** On native arm64 the optional Rust sampler
  is up to 1.9× *slower* than NumPy in release time, and never more than 1%
  faster. This reverses the repository's earlier Windows/x86 result, where Rust
  was 2.2× faster on continuous data. The faster backend depends on the platform.
- **Rosetta.** The earlier Rosetta 2 (x86-64) environment is about 1.3× slower
  end-to-end than native arm64.
- **Fixed-noise diagnostic (μ = 0.3, n = 2,000).** In the B sweep, the calibrated
  per-replicate noise grows as √B. Holding it instead at its B = 200 value reverses
  the pattern: from B = 50 to B = 1,000, mean width *falls* 34% (coverage 99.7% →
  97.3%) instead of rising 117% (95.0% → 100%). The widening therefore tracks the
  calibration's noise growth, not the extra replicates. This is a diagnostic: the
  fixed-noise cells do not have a matched privacy level. See
  [FIXED_NOISE_RESULTS.md](FIXED_NOISE_RESULTS.md).

## 2. Summary table

| Stage | Configurations | Trials | Main result |
| --- | ---: | ---: | --- |
| Baseline reproduction | 1 | 1,000 | Byte-identical to `matched_coverage.json`: deconvolution 89.5% [87.4, 91.3], asymptotic 97.6% |
| μ sweep (n=2000, B=200) | 3 | 3,000 | Deconvolution 99.1% at μ=0.3 (r=2.76); 89.5% at μ=1; 90.2% at μ=3 |
| B sweep (n=2000; μ=0.3, 1) | 10 (+2 reruns) | 12,000 | At μ=0.3, coverage rises from 95.0% (B=50) to 100% (B=1000): noise grows as √B |
| n sweep (n ≤ 10,000; B ≤ 500) | 18 | 18,000 | All 9 cells with r ≤ 1.31 near nominal, all 9 with r ≥ 1.38 overcover; at n=10,000, μ=0.3, B ≤ 200 recovers 89–91% |
| Cross-distribution validation | 42 | 42,000 | r ≤ 1.3 rule right in 30 of 42; width inflation the same across distributions within 0.012; B effect found |
| Held-out rule test | 79 | 157,000 | f(r, B) model: f RMSE 0.020, coverage RMSE 1.1 pt, 69 of 70 cells classified correctly; universal rule 64, B-threshold 63 |
| Penalty mechanism (exploratory) | 10 × 3 penalties | 10,000 releases | Scaling the penalty with B removes most of the B dependence; without the penalty, intervals undercover |
| Fixed-noise diagnostic (n=2000, μ=0.3) | 3 B × 2 conditions | 6,000 (2,000 new) | Fixed per-replicate SD: width −34% from B=50 to 1000 (99.7% → 97.3%); calibrated: +117% (95.0% → 100%) |
| Throughput (native arm64) | 40 × 2 backends | 4,800 timed inferences | NumPy end-to-end: discrete 4.3–7.4 ms at every size; continuous 4.3–261 ms, growing with n·B; fit 3.9–5.1 ms |
| Throughput (Rosetta x86-64) | 40 | 2,400 timed inferences | About 1.3× slower than native end-to-end (fit 1.28–1.33×) |

**Experiment count, accounting for overlaps.**

- 243,000 coverage trials were run in total. Removing exact duplicates leaves
  **234,000 distinct simulated trials** in **144 distinct (distribution, n, B, μ)
  configurations**: 65 in the earlier stages and 79 held out. The duplicates are:
  - the μ sweep's μ=1 cell, which replays the baseline;
  - the B sweep's two original-stream reruns, which replay μ-sweep cells;
  - the n sweep's six n=2000 cells, which are byte-identical to B-sweep cells.
- Two further configurations (B=200, μ ∈ {0.3, 1}, n=2000) appear twice with
  *different* random streams: the μ sweep and the B sweep's matched grid.
- The penalty experiment reuses 10 held-out configurations with a new seed and
  three penalties.
- The fixed-noise diagnostic is counted separately and is not in the totals
  above. Its calibrated cells and its B = 200 fixed-noise cell replay B-sweep cells
  exactly, so it adds 2,000 distinct trials in two new noise settings.

## 3. Baseline reproduction

[coverage.py](coverage.py) at its defaults runs 1,000 trials on
`clip(N(.5, 1), 0, 1)`, n=2000, B=200, μ=1, seed 20261021. Run in the original
Anaconda environment, it reproduces [matched_coverage.json](matched_coverage.json)
**byte for byte**:

- deconvolution: 895 of 1,000 covered, 89.5% [87.4, 91.3];
- asymptotic interval: 97.6%.

The full run took 10.44 s wall-clock. The new options added to `coverage.py`
(`--mu`, `--replicates`, `--n`, `--matched-datasets`) are backward-compatible: at
their defaults the output is unchanged, which section 11 rechecks.

## 4. Coverage sweeps on one distribution (μ, B and n)

All three sweeps use `clip(N(.5, 1), 0, 1)` (σₓ = 0.4303), seed 20261021, and
1,000 trials per cell. Detailed reports: [μ sweep](MU_SWEEP_RESULTS.md),
[B sweep](B_SWEEP_RESULTS.md), [n sweep](N_SWEEP_RESULTS.md).

- **Privacy level** (n=2000, B=200):

  | μ | r | Deconvolution coverage | Asymptotic coverage |
  | ---: | ---: | ---: | ---: |
  | 0.3 | 2.76 | 99.1% | 99.0% |
  | 1 | 0.83 | 89.5% | 97.6% |
  | 3 | 0.28 | 90.2% | 97.0% |

  ![Coverage vs μ](figures/coverage_vs_mu.png)

- **Replicates** (n=2000; datasets matched across cells by replaying the original
  stream):
  - Because the calibrated noise grows as √B, more replicates make coverage
    *more* conservative. At μ=0.3, coverage goes from 95.0% (B=50) to 100%
    (B=1000).
  - At μ=1, B ≤ 500 stays near 90%; B=1000 gives 92.3%.
  - **Fixed-noise diagnostic** ([details](FIXED_NOISE_RESULTS.md)). The B sweep
    fixes μ, so the per-replicate noise SD rises with B (0.013, 0.027 and 0.059 at
    B = 50, 200 and 1,000). At fixed n that is 1.38, 2.76 and 6.16 times the
    sampling SE of the mean (0.0096). The diagnostic instead fixes the SD at 0.027
    for every B, which is equivalent to μ_eff = 0.3·√(B/200). Each trial reuses
    the same datasets, bootstrap draws and standard-normal draws; only the scale
    changes.

    | Condition | B | Noise SD | Coverage [95% exact CI] | Mean width |
    | --- | ---: | ---: | --- | ---: |
    | Calibrated (μ = 0.3) | 50 | 0.0133 | 95.0% [93.5, 96.3] | 0.0397 |
    | Calibrated (μ = 0.3) | 200 | 0.0265 | 99.3% [98.6, 99.7] | 0.0527 |
    | Calibrated (μ = 0.3) | 1000 | 0.0593 | 100% [99.6, 100] | 0.0861 |
    | Fixed noise | 50 | 0.0265 | 99.7% [99.1, 99.9] | 0.0658 |
    | Fixed noise | 200 | 0.0265 | 99.3% [98.6, 99.7] | 0.0527 |
    | Fixed noise | 1000 | 0.0265 | 97.3% [96.1, 98.2] | 0.0433 |

    With noise fixed, more replicates narrow the interval: width fell 34% and was
    smaller in all 1,000 paired trials at B = 1,000. Under the calibration, width
    rose 117%. No fit failed. The calibrated cells reproduce `coverage_b_sweep.json`
    and every per-trial endpoint exactly. Because the privacy level is not matched
    across B, this separates the two factors but does not by itself justify a
    change to the method.

- **Sample size** (n ∈ {500, 2000, 10000} × B ∈ {50, 200, 500} × μ ∈ {0.3, 1}):
  - A larger n restores nominal coverage. At μ=0.3, n=10,000, coverage is 89.3%
    at B=50 and 90.6% at B=200.
  - These cells separate cleanly at r between 1.31 and 1.38. That is the origin
    of the "r ≤ 1.3" rule tested later.

  ![Coverage across n, B and μ](figures/n_sweep_coverage_heatmap.png)
  ![Width across n, B and μ](figures/n_sweep_width_heatmap.png)

Deconvolution converged in every one of these 33,000 trials. The only numerical
event was Algorithm 2's designed clamp of the signal variance at zero, in a
handful of very-high-noise trials.

## 5. Cross-distribution validation (Phase 5)

Detailed report: [VALIDATION_RESULTS.md](VALIDATION_RESULTS.md).

**Design.**

- Three distributions on the bounds (0, 1), each with known mean and variance:
  clipped normal, Bernoulli(0.4) and Beta(2, 5).
- New seed 20261211.
- Seven target values of r.
- Two arms: (B=100, μ=0.5) and (B=400, μ=1). The arms share n, so B and μ
  changed together.
- 42,000 trials.

**Findings.**

- **Distribution did not matter.** Width inflation f (mean deconvolution width ÷
  the oracle width 2·z₀.₉₅·σₓ/√n) agreed across the three distributions within
  0.012 at every (r, B).
- **The universal rule was too coarse.** It classified 30 of 42 cells correctly
  (28 of 36 away from the boundary). Its errors came from B: B=100 overcovered
  already at r ≈ 1.2, while B=400 stayed near nominal at r ≈ 1.4–1.6.
- **Open question.** Because B and μ moved together, the design could not say
  whether B or μ was responsible. Phase 6 was built to answer that.

## 6. Held-out validation of a parameter-selection rule (Phase 6)

**Question.** Can deconvolution coverage and interval width be predicted from
the noise ratio r *and* the replicate count B, on configurations that played no
part in building the predictor?

### 6.1 What is mathematics and what is observation

*Mathematical (follows from the definitions and the code):*

- Under the paper's asymptotic calibration, the per-replicate noise sd is
  σ = 1.125·√B/(n·μ) and the sampling sd of the mean is σₓ/√n. Their ratio is
  exactly **r = 1.125·√B/(√n·μ·σₓ)**. In all 139 cells that store their noise sd
  (n sweep, Phase 5 validation, held-out), that sd divided by σₓ/√n equals r
  within 4.4e-16.
- r grows as √B and 1/μ and falls as 1/√n and 1/σₓ. At fixed (n, μ), adding
  replicates raises the noise in every replicate. At fixed (B, μ), n must grow
  as 1/r² to reduce it.
- The reference deconvolution divides the release by the noise sd before fitting
  (`z = y/σ`), places its grid at data quantiles in those units, and adds the
  fixed penalty 0.1·‖α‖ to a log-likelihood summed over B observations. In the
  Gaussian limit (bootstrap means approximately N(x̄, σₓ²/n)), its input in
  z-units is a sample of size B from N(x̄/σ, 1 + 1/r²) whose signal part has sd
  1/r. **Its behavior can therefore depend only on (r, B)**, plus small effects
  from non-normality of the mean and from rounding of the observation-bin edges.
  μ, n and σₓ enter only through r. B also enters directly, because it sets
  both the sample size of the fit and the relative weight of the penalty
  (0.1/B per observation).

*Empirical (everything below):* how strongly f and coverage depend on (r, B),
the fitted exponents, the thresholds, and the mechanism.

### 6.2 Protocol: rules frozen before held-out data existed

1. **Development data**: every existing cell from the μ, B and n sweeps and the
   Phase 5 validation. Exact duplicates were removed (the n sweep's n=2000 cells
   are byte-identical to the B sweep's matched cells), leaving 67 unique cells.
   The 63 with r ≤ 3 were used for fitting.
2. **Candidate rules**, fitted only on development data
   ([coverage_rules.py](coverage_rules.py)):
   - *Universal*: acceptable iff r ≤ 1.3 (from the n sweep).
   - *B-dependent threshold*: acceptable iff r ≤ r*(B) = 0.396·B^0.230,
     a power law through the per-B points where the observed f crosses f* = 1.083.
   - *Continuous*: f(r, B) = √(0.809 + 0.709·(1 + r²)^1.532·B^−0.426), with
     coverage = 2Φ(1.645·0.983·f) − 1; acceptable iff predicted coverage ≤ 92%.
   - *r-only comparator* (not a candidate): the same width form without B.
   - "Acceptable" means true coverage ≤ 92%, i.e. at most 2 points conservative.
3. **Freezing.** Rules, the 79-cell held-out design, every cell's predictions, the
   seed and the evaluation protocol were written to
   [coverage_rules_frozen.json](coverage_rules_frozen.json) at 2026-12-11 23:33 UTC
   with a SHA-256 of their content. The held-out runner refuses to run if that
   content changes, and a test checks the same thing. A 6-cell smoke test of the
   runner used the held-out seed after freezing; it could not influence the rules.
4. **Held-out design** ([coverage_heldout.py](coverage_heldout.py)), new seed
   20261212. Every cell is a (distribution, n, B, μ) combination not run before:
   - *Block A, B varies at fixed μ = 0.5*: B ∈ {50, 100, 200, 400, 800} at target
     r ∈ {0.9, 1.15, 1.5, 1.9, 2.4} (clipped normal) and r ∈ {1.15, 1.5, 1.9}
     (Bernoulli(0.4), Beta(2, 5)). n is recalibrated per cell:
     n = round((1.125·√B/(r·μ·σₓ))²), from 237 to 120,045. 55 cells.
   - *Block M, μ varies at fixed B*: μ ∈ {0.2, 2.0} at B ∈ {100, 400} and
     r ∈ {1.15, 1.5, 1.9} (clipped normal, Bernoulli). Together with block A's
     μ = 0.5 this gives three μ levels at matched (B, r). Because n must scale as
     1/μ², μ = 2 pushes n down to 37–517, which also stress-tests small samples.
     24 cells.
5. **Trials.** 1,000 per cell. Pre-registered extension: the 26 cells whose 95%
   Clopper–Pearson interval contained 92% were extended to 4,000 trials (trials
   1,001–4,000 of the same streams). Cells still straddling 92% are
   "unresolved" and excluded from classification accuracy. In total
   **157,000 held-out trials**.

### 6.3 Results

**Convergence and numerical failures.**

- Deconvolution converged in all 157,000 held-out trials.
- No interval had a non-finite or inverted endpoint.

**B matters at fixed μ; μ does not matter at fixed (B, r).**

- **B effect.** In block A, width inflation f falls monotonically with B in 10 of
  11 (distribution, r) rows. The exception is r ≈ 0.9, where f is flat at about
  0.975 from B=400 to 800. Clipped normal example:

  | r | B=50 | B=100 | B=200 | B=400 | B=800 |
  | ---: | ---: | ---: | ---: | ---: | ---: |
  | 1.15 | 1.150 | 1.064 | 1.014 | 0.991 | 0.985 |
  | 1.5 | 1.324 | 1.192 | 1.115 | 1.060 | 1.025 |
  | 1.9 | 1.540 | 1.388 | 1.266 | 1.181 | 1.114 |
  | 2.4 | 1.855 | 1.638 | 1.494 | 1.374 | 1.273 |

  Bernoulli and Beta agree with these values within 0.013 at every (r, B).

- **No μ effect.** Across μ ∈ {0.2, 0.5, 2.0} at fixed (distribution, B, r), f
  varies by at most **0.012** in all 12 groups. The typical standard error of f is
  0.001–0.008. This holds even where μ = 2 forces n down to 37–129. The B and μ
  confound of Phase 5 is therefore resolved in favor of B, as section 6.1 predicts.

![Width inflation vs r by B](figures/heldout_inflation.png)

![μ invariance](figures/heldout_mu_invariance.png)

**Continuous prediction errors**, held-out (frozen predictions; 79 cells):

| Model | f bias | f MAE | f RMSE | f max abs | Coverage bias (pred − obs) | Coverage MAE | Coverage RMSE | Standardized residual mean / sd | Share of cells with abs z > 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| f(r, B) model | −0.003 | 0.015 | **0.020** | 0.056 | +0.53 pt | 0.79 pt | **1.08 pt** | −0.87 / 1.43 | 23% |
| r-only comparator | −0.015 | 0.084 | 0.109 | 0.342 | +0.53 pt | 1.48 pt | 1.74 pt | −1.01 / 2.94 | 58% |

- **Held-out error matches development error.** The f RMSE of 0.020 equals the
  in-sample 0.020 and is better than the development leave-one-B-out estimate
  of 0.026.
- **Distributions.** By distribution, f RMSE is 0.020 (clipped normal), 0.019
  (Bernoulli) and 0.022 (Beta).
- **Not exact to Monte Carlo precision.** Coverage residuals have sd 1.43
  rather than 1, and observed coverage is on average 0.5 point below the
  prediction. The link 2Φ(1.645·k·f) − 1 ignores the variability of the width
  across trials. Read predictions as ±1–2 points.

![Held-out prediction accuracy](figures/heldout_prediction.png)

![Rule boundaries by B](figures/heldout_rules.png)

**Classification.** 70 cells are resolved and 9 remain unresolved after 4,000
trials.

| Rule | Correct (of 70) | False accept | False reject | Disputed cells correct (13 resolved) |
| --- | ---: | ---: | ---: | ---: |
| Universal r ≤ 1.3 | 64 | 0 | 6 | 7 |
| B-dependent r ≤ 0.396·B^0.230 | 63 | 0 | 7 | 6 |
| Continuous f(r, B), coverage ≤ 92% | **69** | 0 | 1 | **12** |

- **No false accepts.** No rule accepted a cell that turned out conservative;
  the highest coverage among accepted cells was 90.9%. Every error is a false
  reject: a usable configuration declared too conservative.
- **The universal rule** fails at large B: B ∈ {400, 800} at r ≈ 1.5 are
  acceptable (88.3–90.8%).
- **The B-dependent step rule** fails at B=100, r ≈ 1.15 (coverage 88.9–90.9%,
  7 cells). Its smoothed threshold r*(100) = 1.14 lies just below the tested
  r. This is a weakness of any hard threshold placed by a 2-parameter power law.
- **The continuous rule's single miss** is a knife-edge: clipped normal, B=100,
  μ=2, n=129, predicted 92.03% against observed 89.5%.
- **Unresolved cells.** The 9 cells are B=50 at r ≈ 1.15 and B ∈ {200, 400} at
  r ≈ 1.5, with observed coverage 91.5–92.8%. Their true coverage is within
  about 1 point of the 92% tolerance. Of the 20 cells where the rules disagree, 7
  are among them, so the disputed cases mostly sit at the tolerance itself.

**Exceptions to watch: mild undercoverage.**

- Five cells have a 95% interval entirely below 90%, with coverage 87.0–88.0%:
  - clipped normal at r ≈ 0.9 for B=100 and B=400;
  - Beta at r ≈ 1.15 for B=400 and B=800;
  - Bernoulli, B=400, μ=2, n=399.
- All five have f < 1, and the continuous model predicted coverage below 90%
  for them (e.g. 87.7% predicted at B=800, r=0.9).
- The 92% rules guard against overcoverage only. **At large B and small r,
  deconvolution intervals are slightly too narrow**, by up to about 3 points of
  coverage.

**The asymptotic interval** (Algorithm 2) covers 95.1–99.5%. Deconvolution
intervals are 15–34% narrower than it in every held-out cell. The non-private Wald
interval covers 87.6–92.3%; it is lowest for Bernoulli at n=37 (87.6%), where the
mean itself is visibly non-normal.

### 6.4 Why B matters: the penalty (exploratory mechanism check)

[coverage_penalty_mechanism.py](coverage_penalty_mechanism.py) refits the same
private releases with three penalties. Settings: clipped normal, μ = 0.5, seed
20261213, 1,000 trials per point. It is not part of the frozen evaluation.

| r | B | f, default 0.1 | f, 0.1·B/200 | f, 1e-4 | Coverage default / scaled / weak |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1.15 | 50 | 1.159 | 0.969 | 0.867 | 92.8 / 87.6 / 76.8% |
| 1.15 | 800 | 0.988 | 1.042 | 0.999 | 89.4 / 91.7 / 89.8% |
| 1.9 | 50 | 1.550 | 1.219 | 0.773 | 97.4 / 93.0 / 66.2% |
| 1.9 | 800 | 1.120 | 1.294 | 0.968 | 93.3 / 96.2 / 86.2% |

![Penalty mechanism](figures/heldout_penalty_mechanism.png)

- **Scaling the penalty with B** removes most of the B dependence: the spread of f
  across B=50–800 drops from 0.17 to 0.07 at r ≈ 1.15 and from 0.43 to 0.08 at
  r ≈ 1.9, and what is left slightly reverses.
- **With almost no penalty** the intervals are too narrow and undercover, worst
  at small B and large r.
- **Interpretation.** Near-nominal coverage at moderate r is a balance between
  two effects: widening from the fixed penalty, which shrinks as B grows, and
  narrowing from fitting a deconvolution to only B noisy points. The "threshold"
  is where the penalty's widening overshoots.
- This explains why the earlier results looked as they did. It also means that
  **the rules are specific to the reference estimator's penalty of 0.1 and 5-df
  spline**, and they would have to be refitted if those defaults changed.

## 7. Throughput, scaling and memory (Phase 7)

### 7.1 What existed and what was added

**Existing timing benchmarks.** All of them were measured on Windows x86-64
(Intel) with NumPy 2.2.6:

- [scaling.py](scaling.py): kernel-level sampling, convolution and composition
  timings;
- [rust_sampling.py](rust_sampling.py): NumPy and Rust release and "pipeline" timings
  at n=10,000 and B=2,000;
- [deconvolution_scaling.py](deconvolution_scaling.py): fit time against grid size,
  using the Windows-only `peak_wset`;
- the matched R comparison in [RUST_RESULTS.md](RUST_RESULTS.md).

None of them measured scaling over (n, B), the stages separately, threads,
processes, or per-configuration memory.

**New benchmark.** [throughput.py](throughput.py) adds those measurements and keeps
`rust_sampling.py`'s stage scope:

- *release* = `bootstrap_mean` including validation, clipping, aggregation,
  sampling and noise;
- *reference pipeline* = release + fit + full 1000×1000 mass covariance.

It adds *end-to-end inference* = release + fit + both interval extractions, which
is what a coverage trial does. Imports, data generation, calibration and I/O are
excluded throughout.

### 7.2 Environment

| | Primary (native) | Comparison (existing) |
| --- | --- | --- |
| Hardware | Apple M4 Pro (10 performance + 4 efficiency cores), 24 GiB | same |
| OS | macOS 15.5 | same |
| Python | CPython 3.12.2, **arm64**, python.org build, isolated venv in `.tools/venv-arm64` | Anaconda CPython 3.11.7, **x86-64 under Rosetta 2** |
| NumPy / SciPy | 1.26.4 / 1.11.4 (pinned to match) | 1.26.4 / 1.11.4 |
| BLAS | OpenBLAS 0.3.23 (NumPy) and 0.3.21 (SciPy), armv8 kernels | OpenBLAS 0.3.21, "Nehalem" kernels |
| Threads | 1 (all BLAS/OpenMP variables; verified with threadpoolctl) except in the thread pass | 1 |
| Rust | rustc 1.100.1 (aarch64-apple-darwin, isolated in `.tools/`), extension 0.1.0 built by maturin 1.16 in release mode | not available |

The native environment was created without modifying the Anaconda installation.
Every result file names its environment, and the Rosetta results are kept in a
separate file, [throughput_rosetta.json](throughput_rosetta.json).

### 7.3 Design

- **Grid.** n ∈ {500, 2,000, 10,000, 50,000, 100,000} × B ∈ {50, 200, 500, 1,000}.
- **Data.**
  - *Continuous*: `clip(N(.5, 1), 0, 1)`, mostly unique values, so the sampler
    uses tiled index draws.
  - *Discrete*: 16 repeated values, so the sampler uses exact multinomial counts.
- **Backends.** NumPy and Rust.
- **Privacy level.** μ = 1 throughout. μ only rescales the noise. At two
  workloads, μ ∈ {0.3, 1, 3} changed median fit time by at most 0.3 ms and release
  time by at most 6%, so a μ grid would only duplicate measurements.
- **Timing pass.**
  - One untimed warm-up round, then 60 rounds.
  - Each round runs every (data, n, B) once per backend.
  - Configuration order rotates every round and backend order alternates, so
    drift and order effects are spread out.
  - Reported: median, p90 and p95 of perf_counter_ns stage times.
- **Memory pass.** A fresh process per configuration and backend, recording:
  - peak RSS;
  - its increase over the post-import baseline;
  - the `tracemalloc` peak of one release: the NumPy sampling scratch, which is
    the principal allocation.

  Rust's own heap is invisible to `tracemalloc`. Its sampling memory is the
  analytic 8n-byte input copy plus the 8B-byte output.
- **Thread and process passes.** Subprocesses with 1, 2, 4 and 8 BLAS threads, and
  1, 2, 4 and 8 concurrent single-threaded processes.
- **Runtime.** 373 s natively and 143 s under Rosetta.

### 7.4 Results

![Latency vs n and B](figures/throughput_scaling.png)

Median latency per inference, NumPy sampling, native arm64, ms (p95 in brackets):

| Data | n | B=50 | B=200 | B=500 | B=1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| continuous | 500 | 4.3 [5.0] | 4.9 [5.6] | 5.7 [6.7] | 6.7 [7.9] |
| continuous | 10,000 | 6.0 [6.9] | 10.2 [11.5] | 21.3 [24.4] | 35.7 [38.7] |
| continuous | 100,000 | 21.9 [25.2] | 59.2 [61.4] | 135.3 [142.1] | 261.3 [268.2] |
| discrete | 500 | 4.4 [5.0] | 4.9 [5.6] | 5.6 [6.4] | 6.4 [7.2] |
| discrete | 10,000 | 4.4 [5.1] | 4.7 [5.3] | 5.1 [5.8] | 5.7 [7.0] |
| discrete | 100,000 | 6.2 [6.9] | 6.4 [7.2] | 6.9 [7.8] | 7.4 [8.4] |

In completed inferences per second for one worker, that is 3.8/s for continuous
data at n=100,000, B=1,000, and 136–232/s for every discrete configuration.

**What dominates.**

![Stage composition](figures/throughput_stages.png)

- **Release time grows with the number of draws.**
  - Continuous data: release time grows linearly in n·B, at about 2.6 ns per draw.
    Release is over half of the end-to-end time from n·B ≈ 2×10⁶ (n=10,000,
    B=200) and 98% at n=100,000, B=1,000.
  - Discrete data: the counts sampler's cost is nearly independent of n, at most
    2.6 ms.
- **Fit, intervals and covariance are small and nearly constant.**
  - The deconvolution fit takes 3.9–5.1 ms in every configuration. It sees only
    the B released values and grows slightly with B.
  - Interval extraction takes about 0.01 ms (deconvolution) and 0.1 ms
    (asymptotic).
  - The full mass covariance, included only in the reference "pipeline" scope,
    adds 0.7–0.9 ms.
- **So for discrete data and for continuous data with n·B ≲ 10⁶, the fit
  dominates and an inference costs 4–7 ms.**

**Threads and processes.**

![Parallelism](figures/throughput_parallel.png)

- **More BLAS threads do not help.** Going from 1 to 2, 4 and 8 threads gives no
  consistent gain in any stage.
  - For the large workload, end-to-end time is 2–3% slower at 4–8 threads.
  - Small workloads vary by up to 10% between runs.
  - Sampling and noise do not use BLAS.
  - The fit's linear algebra is tiny: 1,000×5 matrices and a 5×5 Hessian, so
    thread start-up costs as much as the work.
  - The 1000×1000 covariance product gains about 0.1 ms.
- **Independent processes scale almost linearly.** 8 single-threaded processes
  deliver 7.4× (NumPy, n=100,000, B=1,000) and 6.3× (NumPy, n=10,000, B=200)
  the throughput of 1. The smaller workload is limited by process overheads and
  shared memory bandwidth.
- **Practical consequence.** Coverage studies are many independent trials, so
  they should be parallelized across processes, with each process pinned to one
  BLAS thread, as the held-out runner does. They should not be parallelized with
  threads.

**NumPy against Rust.**

![NumPy vs Rust](figures/throughput_numpy_vs_rust.png)

- **On native arm64, Rust is never faster than NumPy by more than 1%.**
  - Continuous data, release stage: NumPy time ÷ Rust time is 0.52–0.95. At
    n=100,000, B=1,000, Rust takes 495 ms against NumPy's 256 ms.
  - Discrete data: the ratio is 0.68–1.01.
- **The repository's own convention gives the same answer.** Rerunning
  `rust_sampling.py` natively (n=10,000, B=2,000; saved to
  [rust_sampling_arm64.json](rust_sampling_arm64.json)) gives release
  speedups of 0.48× for clipped normal, 0.63× for 16 values and 0.56× for the
  preaggregated table. The earlier Windows measurement in `rust_sampling.json`
  was 2.16× for clipped normal.
- **Possible cause (not verified).** The Rust sampler draws indices from
  ChaCha20, whose generic aarch64 path may lack the SIMD acceleration it has on
  x86. NumPy's vectorized PCG64 draws run natively.
- **Whether Rust's advantage depends on data.** On x86 it did: it helped
  continuous data and hurt counts. On this arm64 machine it helps neither.
- **No R comparison.** None of these measurements is a speedup over the authors'
  R implementation. The only matched R comparison remains the one in
  RUST_RESULTS.md, on different hardware.

**Memory.**

![Memory](figures/throughput_memory.png)

- **NumPy sampling scratch is capped.** It grows as 16·n·B bytes until it reaches
  the 32 MiB `memory_bytes` budget. The cap is reached from n·B ≈ 2×10⁶, and the
  largest measured value is 32.1 MiB.
- **Rust and discrete data stay small.** Rust's sampling memory is O(n): at most
  0.8 MiB here. The counts sampler stays below 2 MiB.
- **The fit is small.** Fit, intervals and the full covariance trace about
  8.1 MiB, essentially the 1000×1000 covariance.
- **Process RSS is dominated by the baseline.** Peak process RSS is 89–170 MiB, of
  which about 90 MiB is the interpreter, NumPy and SciPy after import.
- **Memory is not a limiting factor anywhere in this grid.** With the default
  budget it stays bounded for any n·B, and time grows instead. The input array
  (8n bytes) would matter only at around n ≈ 10⁸.
- **Measurement noise.** RSS high-water increases include allocator retention, so
  they vary by about ±20 MiB between neighboring configurations.

**Rosetta against native.** The x86-64 Anaconda environment under Rosetta 2 is
about **1.30×** slower end-to-end (median over the 40 configurations):

- fit: 1.28–1.33× slower;
- release: 0.90–1.42×. Small continuous releases are slightly *faster* under
  Rosetta. Large ones and counts are 1.3–1.4× slower.

The timings reported in the earlier sweep reports were measured under Rosetta.

### 7.5 Where extra compute would help

- **A single inference does not need cloud compute.** Even the heaviest tested
  configuration finishes in about 0.26 s on one laptop core, and most take about
  5 ms.
- **Many-trial simulation studies do.** For example, a 100-configuration grid ×
  1,000 trials at n=100,000, B=1,000, with continuous data, is about 7 core-hours.
  - It parallelizes almost perfectly across processes, so a many-core machine or
    a batch of cloud workers gives near-linear speedups.
  - Each worker should have one BLAS thread and its own random stream, as in
    `coverage_heldout.py`.
- **Faster sampling would help large continuous n·B.** For example, a vectorized
  or SIMD-accelerated native sampler for arm64.
- **Discrete and preaggregated data are already cheap.** About 5 ms, dominated
  by the fit.

## 8. Practical parameter-selection guidance

These recommendations are empirical. They hold for the reference estimator
(penalty 0.1, 5-df spline, 1,000-point grid), alpha = .1 and the asymptotic
calibration.

1. **Compute r.** Use r = 1.125·√B/(√n·μ·σₓ) for the planned (n, B, μ). σₓ is
   the data's standard deviation on the clipped scale. For data on [0, 1],
   σₓ ≤ 0.5, but a smaller σₓ gives a *larger* r. Use a conservative (low)
   guess, or a public prior value; estimating σₓ from the confidential data would
   use privacy budget.
2. **Check the predicted coverage.** Use coverage ≈ 2Φ(1.645·0.983·f) − 1 with
   f = √(0.809 + 0.709·(1 + r²)^1.532·B^−0.426)
   ([coverage_rules.py](coverage_rules.py)). Treat the result as accurate to about
   ±1–2 points within r ≈ 0.8–2.5 and B = 50–800.
3. **Overcoverage limit.** Predicted coverage stays at or below 92% when r is at
   most:

   | B | 50 | 100 | 200 | 400 | 800 |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | Max r for ≤ 92% | 0.96 | 1.15 | 1.35 | 1.55 | 1.77 |
   | Min n at μ=1, σₓ=0.43 | 374 | 517 | 753 | 1,132 | 1,741 |
   | Min n at μ=0.3, σₓ=0.43 | 4,147 | 5,741 | 8,361 | 12,577 | 19,340 |

   Equivalently, n ≳ 8·B^0.54/(μ·σₓ)².
4. **Do not raise B to fix overcoverage.** At fixed (n, μ), r grows as √B faster
   than the tolerated r*(B) ∝ B^0.23. Predicted coverage therefore rises with B.
   For example, at n=10,000, μ=0.3 it is 90% at B=50, 91% at B=200 and 96% at
   B=800.
5. **Large B with small r.** Here f < 1 and deconvolution intervals can
   *undercover* by 1–3 points (held-out cells at 87–88%). If coverage must not
   fall below 90%, prefer B ≤ 200 or use the asymptotic interval. The asymptotic
   interval is conservative (95–99.5%) and 15–34% wider.
6. **Refit if the estimator changes.** The rule reflects the estimator's fixed
   penalty. Any change to `deconvolve` defaults invalidates these numbers until
   they are refitted.

## 9. Limitations and open questions

- **Synthetic data, one estimator, alpha = .1, asymptotic calibration.** Results
  are not finite-sample privacy guarantees. The rules have not been tested for
  other alpha levels, the FFT deconvolution model, or non-mean statistics.
- **The model is good, not exact.** Held-out coverage residuals are 1.4× the
  binomial noise, and observed coverage averages 0.5 points below prediction.
  The coverage link ignores trial-to-trial width variation.
- **Low-r behavior is weakly modeled.** The width model predicts f falling toward
  0.93 as r → 0. Development data at r < 0.6 show f ≈ 1.00–1.03. Predictions
  outside r ≈ 0.8–2.5 should not be relied on.
- **The undercoverage at large B and small r** is consistent with the model but
  was not targeted by the design. A focused run would size it properly.
- **The mechanism check is exploratory.** It used one seed and two r values, and
  it was not pre-registered. A penalty scaled with B, or a data-driven penalty,
  might give near-nominal coverage across B. That is a possible estimator
  improvement, not a tested one.
- **Distributions.** Distribution invariance was shown for three distributions
  with n ≥ 37. Extreme skew, such as Bernoulli(0.02), or very small n could break
  the Gaussian-limit argument.
- **Rust.** The arm64 slowdown was measured on one machine and its cause was not
  diagnosed. The cross-platform conclusion is that Rust's advantage depends on
  the platform.
- **Comparability.** Throughput numbers are from one laptop. They are not
  comparable with the Windows timings in the older reports or with R.

## 10. Reproducibility

From the repository root. The coverage scripts run in either environment;
throughput primary numbers come from the native venv.

```bash
# Baseline (original Anaconda env): must equal matched_coverage.json byte for byte
python -m benchmarks.coverage --trials 1000 --output /tmp/cov.json && cmp /tmp/cov.json benchmarks/matched_coverage.json

# Earlier sweeps
python -m benchmarks.coverage_mu_sweep --trials 1000
python -m benchmarks.coverage_b_sweep --trials 1000
python -m benchmarks.coverage_n_sweep --trials 1000
python -m benchmarks.coverage_validation --trials 1000
python -m benchmarks.coverage_fixed_noise --trials 1000   # ~47 s; checks itself against coverage_b_sweep.json

# Phase 6: rules were frozen once (the command refuses to overwrite the frozen file)
python -m benchmarks.coverage_rules            # dry run: prints the fitted rules
python -m benchmarks.coverage_heldout --jobs 8 # verifies the frozen hash, ~15 min with 8 workers
python -m benchmarks.coverage_penalty_mechanism --trials 1000

# Phase 7: native arm64 environment (isolated; does not touch Anaconda)
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m venv .tools/venv-arm64
.tools/venv-arm64/bin/python -m pip install numpy==1.26.4 scipy==1.11.4 psutil threadpoolctl pytest "maturin>=1.10,<2"
# Rust (optional): official rustup-init with RUSTUP_HOME/CARGO_HOME under .tools, then
.tools/venv-arm64/bin/python -m pip install ./rust
.tools/venv-arm64/bin/python -m benchmarks.throughput --output benchmarks/throughput_native.json
python -m benchmarks.throughput --passes timing memory --backends numpy --output benchmarks/throughput_rosetta.json
.tools/venv-arm64/bin/python -m benchmarks.rust_sampling --repeats 20 --output benchmarks/rust_sampling_arm64.json

# Figures (need matplotlib)
python -m benchmarks.plot_coverage_heldout
python -m benchmarks.plot_throughput
```

All random streams are derived from `SeedSequence` with documented seeds and
spawn keys:

| Seed | Used by |
| --- | --- |
| 20261021 | earlier sweeps |
| 20261211 | validation |
| 20261212 | held-out |
| 20261213 | mechanism |
| 2026 | throughput data |

Re-running a coverage script reproduces every non-timing field.

## 11. Verification performed

- **Baseline.** `python -m benchmarks.coverage --trials 1000` reproduces
  `matched_coverage.json` byte for byte. Default and explicit `--mu 1.0` were
  rechecked after all Phase 6–7 changes.
- **No tracked result changed.** No tracked benchmark JSON changed
  (`git diff --quiet -- 'benchmarks/*.json'`). The new results are new files.
  `rust_sampling.json` (Windows) is untouched; the arm64 rerun is
  `rust_sampling_arm64.json`.
- **Frozen rules.** The frozen-rule file's hash is verified by the held-out runner
  and by a test. A tampering test confirms that edits are detected.
- **Tests.** The full test suite passes in both environments: 
  - Anaconda/Rosetta: **79 passed, 12 skipped**. The 12 are the Rust tests,
    skipped because the extension is not installed in that environment.
  - Native arm64 with the Rust extension: **91 passed, 0 skipped**, both via
    `python -m pytest` and plain `pytest`.
  - The one native warning is a SciPy `binom_isf` overflow inside the existing
    `test_accounting.py`, which was not modified.
  - `cargo test` passes: 2 Rust unit tests.
- **Fixed-noise diagnostic.** At B = 200 both conditions give identical endpoints
  and coverage indicators in all 1,000 trials. In 25 trials per B, each release
  equals the bootstrap means plus σ times the same standard normals, exactly. The
  calibrated cells match `coverage_b_sweep.json`, and all 3,000 per-trial
  endpoints match the B sweep's trial CSV with a maximum difference of 0.
- **Unexpected results investigated.** I reviewed every unexpected numerical
  result:
  - Rust slower on arm64: confirmed as an arm64 release build, and reproduced
    with the repository's own script.
  - Undercovering cells: consistent with the model's predictions and with f < 1.
  - Unresolved cells: true coverage within about 1 point of 92%.
  - The noise-ratio identity holds to 4.4e-16 in all 139 cells that store their
    noise sd.

## 12. Files

**New scripts.**

- [coverage_rules.py](coverage_rules.py)
- [coverage_heldout.py](coverage_heldout.py)
- [coverage_penalty_mechanism.py](coverage_penalty_mechanism.py)
- [throughput.py](throughput.py)
- [plot_coverage_heldout.py](plot_coverage_heldout.py)
- [plot_throughput.py](plot_throughput.py)
- [coverage_fixed_noise.py](coverage_fixed_noise.py)

**Changed script.** [coverage_validation.py](coverage_validation.py) gained
optional `seed`/`start` arguments. Its defaults are unchanged.

**New results.**

- [coverage_rules_frozen.json](coverage_rules_frozen.json)
- [coverage_heldout.json](coverage_heldout.json) and
  `coverage_heldout_trials.csv` (written by the script; not committed) (157,000 rows)
- [coverage_penalty_mechanism.json](coverage_penalty_mechanism.json)
- [throughput_native.json](throughput_native.json)
- [throughput_rosetta.json](throughput_rosetta.json)
- [rust_sampling_arm64.json](rust_sampling_arm64.json)
- [coverage_fixed_noise.json](coverage_fixed_noise.json), described in
  [FIXED_NOISE_RESULTS.md](FIXED_NOISE_RESULTS.md)

**New figures.** `figures/heldout_*.png` and `figures/throughput_*.png`.

**Tests.** New tests in `tests/test_coverage_benchmark.py`.

**Production library.** No code under `dp_boot/` or `rust/src` was changed.
