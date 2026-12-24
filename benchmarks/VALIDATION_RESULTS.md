# Independent validation of the noise-ratio rule

**Question.** The [sample-size sweep](N_SWEEP_RESULTS.md) found that deconvolution
coverage was near 90% when

> r = per-replicate noise sd ÷ sampling sd of the mean = 1.125·√B / (√n · mu · σₓ) ≤ 1.3,

and overcovered above that. That rule was fitted on one distribution, one seed
and a 3×3×2 grid. Does it predict coverage on new distributions, new seeds and
new (n, B, mu) combinations chosen to hit specific values of r?

**Short answer: partly. r is the right variable, but one threshold for every B is too coarse.**

- The rule classified **30 of 42** cells correctly. Excluding the r≈1.3
  column, where rounding n puts realized r on either side of the threshold, it
  classified 28 of 36.
- **Distribution barely matters at fixed (r, B).** Skewed Beta(2,5) and
  discrete Bernoulli(0.4) behave like the clipped normal. The ratio of mean
  deconvolution width to oracle width agrees across all three distributions
  within 0.012 in every (r, B) cell.
- **B matters at fixed r.** The B=100 arm already overcovers at r≈1.2 for
  Bernoulli (92.0%) and Beta (91.9%). The B=400 arm stays near nominal through
  r≈1.4 for all three distributions, and through r≈1.6 for two of them. Every
  failure outside the r≈1.3 column except one comes from this B effect. The
  remaining exception is a single undercover cell at r≈0.8, consistent with
  chance.
- Coverage follows width inflation closely. With f = mean width ÷ oracle
  width, the normal-theory value 2Φ(1.645·f) − 1 falls inside the 95%
  Clopper–Pearson interval in 34 of 42 cells.
- A B-specific reading of the data suggests near-nominal coverage (f ≤ 1.05,
  about 91.6%) up to r ≈ 1.09 at B=100 and r ≈ 1.46 at B=400. This is a
  hypothesis from these runs, not a validated rule.

![Coverage vs noise ratio](figures/validation_coverage.png)

**Follow-up:** a [held-out test](FINAL_BENCHMARK_REPORT.md#6-held-out-validation-of-a-parameter-selection-rule-phase-6)
with B varied at fixed mu showed that the B effect is real and mu has no separate
effect. A width model in r and B, frozen before that test, classified 69 of 70
held-out cells correctly.

## Design

| | Value |
| --- | --- |
| Distributions | `clip(N(.5, 1), 0, 1)`; Bernoulli(0.4) (discrete); Beta(2, 5) (right-skewed). All are on the public bounds (0, 1). |
| Target r | 0.8, 1.0, 1.2, 1.3, 1.4, 1.6, 2.0 |
| Arms | (B=100, mu=0.5) and (B=400, mu=1.0). Both give the same √B/mu = 20, so **both arms share n** at each target r and reach comparable r with different B. |
| n | round((1.125·√B/(r_target·mu·σₓ))²); realized r is within 7e-4 of the target |
| Trials | 1,000 per cell; 42 cells; 42,000 trials |
| Fixed | alpha=.1, `reference` estimator, existing calibration (sensitivity 1/n, noise sd 1.125·√B/(n·mu); paper asymptotic calibration, not a finite privacy guarantee) |
| Total runtime | 494 s, sequential, one worker process per cell |

**Known population moments.** Coverage is scored against the true mean, and r
and the oracle width use the true sd. Neither is estimated.

| Distribution | Mean | Variance | sd | How computed |
| --- | ---: | ---: | ---: | --- |
| clip(N(.5, 1), 0, 1) | 0.5 | 0.185128 | 0.430265 | mean by symmetry; variance by numerical integration (`scipy.integrate.quad`) of the censored normal, including the point masses at 0 and 1 |
| Bernoulli(0.4) | 0.4 | 0.24 | 0.489898 | p, p(1−p) |
| Beta(2, 5) | 2/7 = 0.285714 | 10/392 = 0.025510 | 0.159719 | a/(a+b), ab/((a+b)²(a+b+1)) |

Beta(2,5) has the smallest sd. It therefore needs the largest n for a given r
(n from 4,961 to 31,008). Bernoulli needs the smallest (527 to 3,296).

**Random streams (new and independent of earlier sweeps).**

- Root seed 20261211. Earlier sweeps used 20261021.
- Datasets come from `SeedSequence(20261211, spawn_key=(d, 0, n))`, where d is
  the distribution index. Datasets therefore match between the two B arms at
  the same (distribution, n), and differ across n and distribution.
- Trial i's resampling and noise come from
  `SeedSequence(20261211, spawn_key=(d, 1, i))`. Each trial gets the same
  stream in every cell of a distribution, so B, n and mu are compared on
  common random numbers.
- Tests confirm that the two arms see byte-identical datasets
  (blake2b digests in the trials CSV).

**Non-private reference intervals.** No privacy noise is added to either one.

- *Oracle width* = 2·z₀.₉₅·σₓ/√n, using the known population sd. It is the
  width of an exactly normal 90% interval for the mean. It is the denominator of
  every "width / oracle" ratio, including f.
- *Wald interval*, computed per trial on the same data:
  x̄ ± z₀.₉₅·s/√n, where s is the sample sd with ddof=1. Its coverage shows what
  a standard non-private interval achieves on these exact datasets. It covers
  88.9–92.5% in every cell, and its 95% interval contains 90% in every cell
  except the clipped-normal r≈1.0 dataset (92.5%), which both arms share. Most important, it shows **no** trend in r or B, so the trends in
  deconvolution coverage come from the private procedure, not from the data
  draws.

**Classification.** A cell's observed class comes from the 95% Clopper–Pearson
interval for its coverage:

- *near-nominal* if the interval contains 90%;
- *overcover* if its lower bound is above 90%;
- *undercover* if its upper bound is below 90%.

The rule predicts *near-nominal* for realized r ≤ 1.3 and *overcover*
otherwise. Predictions use realized r, not the target.

**Measurement.** These conditions match the n sweep:

- one worker process per cell;
- BLAS/OpenMP pinned to 1 thread, verified with threadpoolctl;
- median per-trial stage times;
- per-trial `tracemalloc` peak, plus worker peak RSS.

## Coverage and width

Deconvolution coverage, 95% CP intervals, width inflation, and the rule's
verdict for every cell:

| Distribution | B | μ | target r | n | realized r | Deconv. coverage (95% CP) | Width / oracle | Predicted | Observed | Rule |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|
| clip(N(.5, 1), 0, 1) | 100 | 0.5 | 0.8 | 4273 | 0.8000 | 87.7 [85.5, 89.7] | 0.993 | near-nominal | undercover | ✗ |
| clip(N(.5, 1), 0, 1) | 400 | 1.0 | 0.8 | 4273 | 0.8000 | 88.3 [86.1, 90.2] | 0.971 | near-nominal | near-nominal | ✓ |
| clip(N(.5, 1), 0, 1) | 100 | 0.5 | 1.0 | 2735 | 0.9999 | 91.7 [89.8, 93.3] | 1.025 | near-nominal | near-nominal | ✓ |
| clip(N(.5, 1), 0, 1) | 400 | 1.0 | 1.0 | 2735 | 0.9999 | 90.7 [88.7, 92.4] | 0.976 | near-nominal | near-nominal | ✓ |
| clip(N(.5, 1), 0, 1) | 100 | 0.5 | 1.2 | 1899 | 1.2000 | 91.5 [89.6, 93.2] | 1.073 | near-nominal | near-nominal | ✓ |
| clip(N(.5, 1), 0, 1) | 400 | 1.0 | 1.2 | 1899 | 1.2000 | 89.1 [87.0, 91.0] | 0.994 | near-nominal | near-nominal | ✓ |
| clip(N(.5, 1), 0, 1) | 100 | 0.5 | 1.3 | 1618 | 1.3000 | 91.0 [89.1, 92.7] | 1.112 | overcover | near-nominal | ✗ |
| clip(N(.5, 1), 0, 1) | 400 | 1.0 | 1.3 | 1618 | 1.3000 | 89.9 [87.9, 91.7] | 1.019 | overcover | near-nominal | ✗ |
| clip(N(.5, 1), 0, 1) | 100 | 0.5 | 1.4 | 1395 | 1.4001 | 91.9 [90.0, 93.5] | 1.155 | overcover | overcover | ✓ |
| clip(N(.5, 1), 0, 1) | 400 | 1.0 | 1.4 | 1395 | 1.4001 | 90.4 [88.4, 92.2] | 1.031 | overcover | near-nominal | ✗ |
| clip(N(.5, 1), 0, 1) | 100 | 0.5 | 1.6 | 1068 | 1.6001 | 94.9 [93.3, 96.2] | 1.241 | overcover | overcover | ✓ |
| clip(N(.5, 1), 0, 1) | 400 | 1.0 | 1.6 | 1068 | 1.6001 | 91.6 [89.7, 93.2] | 1.091 | overcover | near-nominal | ✗ |
| clip(N(.5, 1), 0, 1) | 100 | 0.5 | 2.0 | 684 | 1.9995 | 97.4 [96.2, 98.3] | 1.439 | overcover | overcover | ✓ |
| clip(N(.5, 1), 0, 1) | 400 | 1.0 | 2.0 | 684 | 1.9995 | 95.0 [93.5, 96.3] | 1.216 | overcover | overcover | ✓ |
| Bernoulli(0.4) | 100 | 0.5 | 0.8 | 3296 | 0.8000 | 88.4 [86.3, 90.3] | 0.992 | near-nominal | near-nominal | ✓ |
| Bernoulli(0.4) | 400 | 1.0 | 0.8 | 3296 | 0.8000 | 89.7 [87.6, 91.5] | 0.976 | near-nominal | near-nominal | ✓ |
| Bernoulli(0.4) | 100 | 0.5 | 1.0 | 2109 | 1.0001 | 90.0 [88.0, 91.8] | 1.024 | near-nominal | near-nominal | ✓ |
| Bernoulli(0.4) | 400 | 1.0 | 1.0 | 2109 | 1.0001 | 88.9 [86.8, 90.8] | 0.976 | near-nominal | near-nominal | ✓ |
| Bernoulli(0.4) | 100 | 0.5 | 1.2 | 1465 | 1.1999 | 92.0 [90.1, 93.6] | 1.079 | near-nominal | overcover | ✗ |
| Bernoulli(0.4) | 400 | 1.0 | 1.2 | 1465 | 1.1999 | 89.8 [87.8, 91.6] | 0.998 | near-nominal | near-nominal | ✓ |
| Bernoulli(0.4) | 100 | 0.5 | 1.3 | 1248 | 1.3001 | 92.6 [90.8, 94.1] | 1.108 | overcover | overcover | ✓ |
| Bernoulli(0.4) | 400 | 1.0 | 1.3 | 1248 | 1.3001 | 90.8 [88.8, 92.5] | 1.014 | overcover | near-nominal | ✗ |
| Bernoulli(0.4) | 100 | 0.5 | 1.4 | 1076 | 1.4001 | 92.3 [90.5, 93.9] | 1.144 | overcover | overcover | ✓ |
| Bernoulli(0.4) | 400 | 1.0 | 1.4 | 1076 | 1.4001 | 90.2 [88.2, 92.0] | 1.035 | overcover | near-nominal | ✗ |
| Bernoulli(0.4) | 100 | 0.5 | 1.6 | 824 | 1.6000 | 94.2 [92.6, 95.6] | 1.236 | overcover | overcover | ✓ |
| Bernoulli(0.4) | 400 | 1.0 | 1.6 | 824 | 1.6000 | 92.2 [90.4, 93.8] | 1.087 | overcover | overcover | ✓ |
| Bernoulli(0.4) | 100 | 0.5 | 2.0 | 527 | 2.0007 | 98.3 [97.3, 99.0] | 1.434 | overcover | overcover | ✓ |
| Bernoulli(0.4) | 400 | 1.0 | 2.0 | 527 | 2.0007 | 95.1 [93.6, 96.4] | 1.219 | overcover | overcover | ✓ |
| Beta(2, 5) | 100 | 0.5 | 0.8 | 31008 | 0.8000 | 89.2 [87.1, 91.1] | 0.993 | near-nominal | near-nominal | ✓ |
| Beta(2, 5) | 400 | 1.0 | 0.8 | 31008 | 0.8000 | 89.5 [87.4, 91.3] | 0.970 | near-nominal | near-nominal | ✓ |
| Beta(2, 5) | 100 | 0.5 | 1.0 | 19845 | 1.0000 | 91.7 [89.8, 93.3] | 1.029 | near-nominal | near-nominal | ✓ |
| Beta(2, 5) | 400 | 1.0 | 1.0 | 19845 | 1.0000 | 90.4 [88.4, 92.2] | 0.977 | near-nominal | near-nominal | ✓ |
| Beta(2, 5) | 100 | 0.5 | 1.2 | 13781 | 1.2000 | 91.9 [90.0, 93.5] | 1.079 | near-nominal | overcover | ✗ |
| Beta(2, 5) | 400 | 1.0 | 1.2 | 13781 | 1.2000 | 90.0 [88.0, 91.8] | 1.002 | near-nominal | near-nominal | ✓ |
| Beta(2, 5) | 100 | 0.5 | 1.3 | 11743 | 1.3000 | 93.2 [91.5, 94.7] | 1.120 | near-nominal | overcover | ✗ |
| Beta(2, 5) | 400 | 1.0 | 1.3 | 11743 | 1.3000 | 90.1 [88.1, 91.9] | 1.014 | near-nominal | near-nominal | ✓ |
| Beta(2, 5) | 100 | 0.5 | 1.4 | 10125 | 1.4000 | 93.2 [91.5, 94.7] | 1.151 | overcover | overcover | ✓ |
| Beta(2, 5) | 400 | 1.0 | 1.4 | 10125 | 1.4000 | 91.1 [89.2, 92.8] | 1.035 | overcover | near-nominal | ✗ |
| Beta(2, 5) | 100 | 0.5 | 1.6 | 7752 | 1.6000 | 94.3 [92.7, 95.7] | 1.237 | overcover | overcover | ✓ |
| Beta(2, 5) | 400 | 1.0 | 1.6 | 7752 | 1.6000 | 91.7 [89.8, 93.3] | 1.089 | overcover | near-nominal | ✗ |
| Beta(2, 5) | 100 | 0.5 | 2.0 | 4961 | 2.0001 | 97.1 [95.9, 98.0] | 1.433 | overcover | overcover | ✓ |
| Beta(2, 5) | 400 | 1.0 | 2.0 | 4961 | 2.0001 | 94.0 [92.3, 95.4] | 1.221 | overcover | overcover | ✓ |


![Rule check](figures/validation_rule_heatmap.png)

**Convergence and numerical failures.**

- Deconvolution converged in all 42,000 trials.
- There were no non-finite, inverted or zero-width intervals from either method.
- The asymptotic interval clamped its signal-variance estimate at zero in 3
  trials: clipped normal B=100 r≈2; Beta B=100 r≈1.6 and r≈2. These are the
  noisiest B=100 cells, which is expected.

**The asymptotic interval** (Algorithm 2) still overcovers everywhere:

- coverage 96.7–99.0%;
- width 1.31–1.85 × oracle.

Deconvolution is 20–32% narrower than it in every cell. Asymptotic coverage
does not inform the rule and is listed in the appendix.

## Does the threshold predict coverage?

**Confusion matrix** (rows: prediction; columns: observed class):

| Predicted \ observed | undercover | near-nominal | overcover |
| --- | ---: | ---: | ---: |
| near-nominal (r ≤ 1.3) | 1 | 16 | 3 |
| overcover (r > 1.3) | 0 | 8 | 14 |

By arm, the rule was correct in 16/21 cells at B=100 and 14/21 at B=400.

**The 12 exceptions** fall into three groups.

1. **Boundary rounding (4 cells, r≈1.3 column).** Realized r ranges from 1.29998
   (Beta) to 1.30014. Clipped normal and Bernoulli land just above 1.3, so the
   rule predicts overcover; Beta lands just below.
   - Exceptions: clipped normal B=100 (91.0%) and B=400 (89.9%), and Bernoulli
     B=400 (90.8%), all near nominal; Beta B=100 overcovers (93.2%).
   - A threshold at exactly the target value cannot be tested this way. These
     cells show that coverage near r=1.3 depends on B rather than on which side
     of 1.3 a rounding error falls.

2. **B-dependence (7 cells).** This is the substantive failure.
   - **B=100 overcovers earlier.** Bernoulli at r≈1.2 covers 92.0% [90.2, 93.6];
     Beta at r≈1.2 covers 91.9% [90.0, 93.5].
   - **B=400 overcovers later.** At r≈1.4, all three distributions are near
     nominal: clipped normal 90.4%, Bernoulli 90.2%, Beta 91.1%. At r≈1.6,
     clipped normal (91.6%) and Beta (91.7%) are still near nominal; Bernoulli
     (92.2%) is just over.
   - Width inflation shows why. At the same r, B=100 inflates more than B=400:
     1.074–1.079 vs 0.994–1.002 at r≈1.2, and 1.433–1.439 vs 1.216–1.221 at
     r≈2.
   - The n sweep could not separate B from r. Its near-nominal cells mixed
     B=50–500 at r ≤ 1.31, and its first overcovering cells were at r ≥ 1.38,
     a gap this grid now fills.
   - Caveat: in this design B and mu change together between the arms. The
     earlier [B sweep](B_SWEEP_RESULTS.md) held mu fixed and found the same
     direction, so B is the likely driver, but this run alone cannot separate
     them.

3. **Chance (1 cell).** Clipped normal, B=100, r≈0.8: 87.7% [85.5, 89.7], whose
   upper bound misses 90% by 0.3 points.
   - The Wald interval on the same datasets covers only 89.7%, and the width
     ratio is 0.993, about what is needed for 90%.
   - With 42 cells, about two cells per side would be expected to exclude 90%
     by chance even if all were exactly calibrated.
   - No other cell undercovers, and B=400 on the same datasets gives 88.3%
     [86.2, 90.2].

**Skewed and discrete distributions.** Neither produced a distribution-specific
exception.

- All seven exceptions involving Bernoulli or Beta are B-dependence or
  boundary cases. They follow the same B pattern as the clipped normal, which
  has the same kind of exceptions at B=400, r≈1.4 and r≈1.6.
- The Bernoulli and Beta B=100 r≈1.2 overcover (92.0%, 91.9%) is close to the
  clipped normal at the same cell (91.5% [89.6, 93.1], whose lower bound is
  just under 90%). All three have f between 1.073 and 1.079.
- Width inflation at fixed (r, B), across distributions:

| B | r≈0.8 | r≈1.0 | r≈1.2 | r≈1.3 | r≈1.4 | r≈1.6 | r≈2.0 |
| 100 | 0.992–0.993 | 1.024–1.029 | 1.073–1.079 | 1.108–1.120 | 1.144–1.155 | 1.236–1.241 | 1.433–1.439 |
| 400 | 0.970–0.976 | 0.976–0.977 | 0.994–1.002 | 1.014–1.019 | 1.031–1.035 | 1.087–1.091 | 1.216–1.221 |

![Width inflation](figures/validation_width.png)

**Why distribution drops out.** The deconvolution estimator sees B noisy
replicate means. Before noise, each one is approximately N(x̄, σₓ²/n); after
noise, each one is that plus N(0, sd²). In units of the sampling sd, the
problem depends only on r and B.

- Skew enters only through the third moment of the mean. Here the skewness of x̄ is at
  most 0.018 (Bernoulli at n=527; Beta's is at most 0.0085).
- Discreteness enters only through the lattice spacing of x̄, which is
  at most 0.09 sampling sd (Bernoulli at n=527).
- Both are negligible at these n. The finding that distribution does not matter
  therefore holds **at these sample sizes**. It was not stress-tested at small n
  or extreme skew; see Limits.

## Coverage model

If the centered interval is approximately normal with the right center, its
coverage should be about 2Φ(1.645·f) − 1. Deconvolution center error sd ÷
sampling sd is 0.96–1.05 in every cell, so the center is right.

- Across 42 cells, that prediction falls inside the observed 95% CP interval in
  **34**.
- Residual (observed − predicted): mean −0.57 points, sd 0.87 points. The
  binomial sd at 90% and 1,000 trials is 0.95 points.
- Cross-distribution test: f measured on the clipped normal, used to predict
  Bernoulli and Beta coverage at the same (r, B), falls inside 23 of 28 CP
  intervals. The residual sd is 0.80 points.

The small negative mean residual means coverage runs slightly below the
normal-theory value for a given width. It does not change the conclusions.

**B-specific thresholds.** Interpolating f in r within each arm:

| Width inflation f | Implied coverage | r at B=100 | r at B=400 |
| ---: | ---: | ---: | ---: |
| 1.05 | ≈91.6% | ≈1.09 | ≈1.46 |
| 1.10 | ≈92.9% | ≈1.26 | ≈1.63 |

A rule of the form "r ≤ r*(B)", with r* increasing in B, fits these data
better than a single 1.3. Two sweeps contribute to this reading: the n sweep
(selection grid) and this run (test grid). Treat it as a hypothesis for a
held-out test, ideally with B varied at fixed mu.

## Runtime and memory

Per-trial stage medians, single-threaded:

- **Release** scales with n·B: 0.27 ms (clipped normal, n=684, B=100) to
  40.9 ms (Beta, n=31,008, B=400). Bernoulli releases take 0.07–0.13 ms
  regardless of n because two-valued data goes through the counts path.
- **Fit** (deconvolution) is 5.5–6.4 ms and is essentially flat in n, B and
  distribution. It sees only the B replicates and its support grid. B=400 is
  0.3–0.8 ms slower than B=100.
- **Asymptotic interval** 0.15–0.21 ms; **deconvolution interval** 17–22 µs.
- **Traced peak per trial** follows n·B up to the resample-budget cap of about
  32.5 MiB, which Beta at B=400 reaches. Bernoulli stays at 1.5 MiB.
- **Worker peak RSS** is 133–351 MiB. It is not monotone in n or B; the
  [n sweep](N_SWEEP_RESULTS.md#runtime-and-memory) traced this to allocator
  retention, not leaks.

![Runtime and memory](figures/validation_cost.png)

The full per-cell table is in the appendix.

**Environment.**

- Apple M4 Pro, macOS 15.5.
- Anaconda CPython 3.11.7 x86_64 under Rosetta 2.
- NumPy 1.26.4, SciPy 1.11.4, OpenBLAS 0.3.21 pinned to 1 thread.
- Absolute times are specific to this translated-x86 setup. Compare them
  within this report, not across machines.

## Limits

- **Skew and discreteness were not stressed.** The smallest n is 527, so the
  sampling distribution of the mean is close to normal in every cell. Small n
  (tens), heavy skew (e.g. Bernoulli(0.02)) or few support points per mean could
  break the invariance.
- **B and mu co-vary between the arms** (100, 0.5) and (400, 1.0). The B effect
  is attributed to B on the basis of the earlier fixed-mu sweep.
- **The threshold is empirical.** Neither 1.3 nor the B-specific values is
  derived. They describe this estimator, calibration and alpha=.1.
- **One run per cell**, 1,000 trials. The CP intervals are about ±1.9 points
  wide at 90%, so cells within about 1 point of 90% are hard to classify.
- **Synthetic data and asymptotic calibration.** This is not a coverage or
  privacy guarantee.

## Baseline compatibility

All earlier outputs were left unchanged:

- `python -m benchmarks.coverage --trials 1000` reproduces
  [matched_coverage.json](matched_coverage.json) byte for byte.
- Rerunning the mu and B sweeps to scratch reproduces every non-timing field of
  their saved JSON, and every per-trial endpoint and convergence flag in their
  CSVs. Only timestamps and stage timings differ.
- `git diff` shows no change to any existing `benchmarks/*.json`.

This run uses a new seed, so it is deliberately independent of those results,
not a replay of them.

## Files and reproduction

- [coverage_validation.py](coverage_validation.py): grid, population moments,
  streams, worker and rule scoring.
- [coverage_validation.json](coverage_validation.json): per-cell summaries,
  counts, Wald reference, diagnostics, center/width analysis, timing, memory,
  confusion matrix, exceptions, reference-interval definitions and environment.
- `coverage_validation_trials.csv` (written by the script; not committed): raw
  per-trial endpoints, Wald interval, convergence, stage timings and data
  digests (42,000 rows).
- [plot_coverage_validation.py](plot_coverage_validation.py) and
  [figures/](figures/): the `validation_*.png` plots.

From the repository root (plotting needs matplotlib):

```powershell
python -m benchmarks.coverage_validation --trials 1000   # optional: --distributions ... --targets ...
python -m benchmarks.plot_coverage_validation
```

## Appendix: secondary metrics

Asymptotic interval, Wald reference and deconvolution center error per cell:

| Distribution | B | target r | Asymptotic coverage | Asym. width / oracle | Deconv/asym width | Wald coverage (95% CP) | Deconv center-error sd / sampling sd | Converged | Clamps |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| clip(N(.5, 1), 0, 1) | 100 | 0.8 | 98.6 | 1.447 | 0.686 | 89.7 [87.6, 91.5] | 1.014 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 400 | 0.8 | 96.8 | 1.307 | 0.743 | 89.7 [87.6, 91.5] | 1.009 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 100 | 1.0 | 98.5 | 1.502 | 0.682 | 92.5 [90.7, 94.1] | 0.965 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 400 | 1.0 | 97.4 | 1.334 | 0.732 | 92.5 [90.7, 94.1] | 0.968 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 100 | 1.2 | 98.6 | 1.542 | 0.696 | 90.4 [88.4, 92.2] | 1.002 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 400 | 1.2 | 97.9 | 1.359 | 0.732 | 90.4 [88.4, 92.2] | 0.992 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 100 | 1.3 | 98.0 | 1.575 | 0.706 | 89.1 [87.0, 91.0] | 1.038 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 400 | 1.3 | 97.2 | 1.386 | 0.735 | 89.1 [87.0, 91.0] | 1.027 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 100 | 1.4 | 98.3 | 1.620 | 0.713 | 89.9 [87.9, 91.7] | 1.036 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 400 | 1.4 | 97.2 | 1.392 | 0.740 | 89.9 [87.9, 91.7] | 1.024 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 100 | 1.6 | 98.4 | 1.691 | 0.734 | 89.3 [87.2, 91.1] | 1.028 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 400 | 1.6 | 97.8 | 1.441 | 0.757 | 89.3 [87.2, 91.1] | 1.018 | 1000 | 0 |
| clip(N(.5, 1), 0, 1) | 100 | 2.0 | 98.7 | 1.855 | 0.776 | 90.0 [88.0, 91.8] | 1.037 | 1000 | 1 |
| clip(N(.5, 1), 0, 1) | 400 | 2.0 | 98.1 | 1.523 | 0.799 | 90.0 [88.0, 91.8] | 1.017 | 1000 | 0 |
| Bernoulli(0.4) | 100 | 0.8 | 98.2 | 1.445 | 0.687 | 90.5 [88.5, 92.2] | 1.008 | 1000 | 0 |
| Bernoulli(0.4) | 400 | 0.8 | 96.7 | 1.313 | 0.743 | 90.5 [88.5, 92.2] | 1.005 | 1000 | 0 |
| Bernoulli(0.4) | 100 | 1.0 | 98.4 | 1.497 | 0.684 | 90.4 [88.4, 92.2] | 1.004 | 1000 | 0 |
| Bernoulli(0.4) | 400 | 1.0 | 97.5 | 1.334 | 0.732 | 90.4 [88.4, 92.2] | 0.997 | 1000 | 0 |
| Bernoulli(0.4) | 100 | 1.2 | 98.3 | 1.548 | 0.697 | 89.9 [87.9, 91.7] | 1.017 | 1000 | 0 |
| Bernoulli(0.4) | 400 | 1.2 | 97.2 | 1.365 | 0.732 | 89.9 [87.9, 91.7] | 1.006 | 1000 | 0 |
| Bernoulli(0.4) | 100 | 1.3 | 98.8 | 1.574 | 0.704 | 90.9 [88.9, 92.6] | 0.977 | 1000 | 0 |
| Bernoulli(0.4) | 400 | 1.3 | 98.7 | 1.380 | 0.735 | 90.9 [88.9, 92.6] | 0.966 | 1000 | 0 |
| Bernoulli(0.4) | 100 | 1.4 | 98.4 | 1.599 | 0.715 | 89.8 [87.8, 91.6] | 1.022 | 1000 | 0 |
| Bernoulli(0.4) | 400 | 1.4 | 96.8 | 1.398 | 0.741 | 89.8 [87.8, 91.6] | 1.013 | 1000 | 0 |
| Bernoulli(0.4) | 100 | 1.6 | 98.5 | 1.678 | 0.737 | 89.8 [87.8, 91.6] | 1.018 | 1000 | 0 |
| Bernoulli(0.4) | 400 | 1.6 | 98.5 | 1.435 | 0.757 | 89.8 [87.8, 91.6] | 1.004 | 1000 | 0 |
| Bernoulli(0.4) | 100 | 2.0 | 99.0 | 1.843 | 0.778 | 89.8 [87.8, 91.6] | 1.022 | 1000 | 0 |
| Bernoulli(0.4) | 400 | 2.0 | 98.6 | 1.524 | 0.800 | 89.8 [87.8, 91.6] | 1.009 | 1000 | 0 |
| Beta(2, 5) | 100 | 0.8 | 97.9 | 1.448 | 0.685 | 90.8 [88.8, 92.5] | 0.989 | 1000 | 0 |
| Beta(2, 5) | 400 | 0.8 | 97.2 | 1.306 | 0.743 | 90.8 [88.8, 92.5] | 0.980 | 1000 | 0 |
| Beta(2, 5) | 100 | 1.0 | 98.4 | 1.503 | 0.685 | 91.1 [89.2, 92.8] | 0.972 | 1000 | 0 |
| Beta(2, 5) | 400 | 1.0 | 97.6 | 1.335 | 0.732 | 91.1 [89.2, 92.8] | 0.964 | 1000 | 0 |
| Beta(2, 5) | 100 | 1.2 | 98.8 | 1.555 | 0.694 | 90.9 [88.9, 92.6] | 0.979 | 1000 | 0 |
| Beta(2, 5) | 400 | 1.2 | 97.2 | 1.369 | 0.732 | 90.9 [88.9, 92.6] | 0.976 | 1000 | 0 |
| Beta(2, 5) | 100 | 1.3 | 98.5 | 1.593 | 0.703 | 89.3 [87.2, 91.1] | 0.997 | 1000 | 0 |
| Beta(2, 5) | 400 | 1.3 | 97.3 | 1.379 | 0.736 | 89.3 [87.2, 91.1] | 0.988 | 1000 | 0 |
| Beta(2, 5) | 100 | 1.4 | 98.5 | 1.615 | 0.713 | 90.3 [88.3, 92.1] | 1.026 | 1000 | 0 |
| Beta(2, 5) | 400 | 1.4 | 97.6 | 1.397 | 0.741 | 90.3 [88.3, 92.1] | 1.015 | 1000 | 0 |
| Beta(2, 5) | 100 | 1.6 | 98.3 | 1.686 | 0.734 | 90.1 [88.1, 91.9] | 1.022 | 1000 | 1 |
| Beta(2, 5) | 400 | 1.6 | 97.5 | 1.441 | 0.756 | 90.1 [88.1, 91.9] | 1.009 | 1000 | 0 |
| Beta(2, 5) | 100 | 2.0 | 98.2 | 1.845 | 0.776 | 88.9 [86.8, 90.8] | 1.053 | 1000 | 1 |
| Beta(2, 5) | 400 | 2.0 | 97.6 | 1.528 | 0.799 | 88.9 [86.8, 90.8] | 1.039 | 1000 | 0 |


## Appendix: runtime and memory per cell

| Distribution | B | target r | n | Release median (ms) | Fit median (ms) | Asym. interval (ms) | Deconv. interval (µs) | Traced peak / trial (MiB) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clip(N(.5, 1), 0, 1) | 100 | 0.8 | 4273 | 1.76 | 5.67 | 0.166 | 17.7 | 6.6 | 211 |
| clip(N(.5, 1), 0, 1) | 400 | 0.8 | 4273 | 4.92 | 5.96 | 0.167 | 17.4 | 26.2 | 178 |
| clip(N(.5, 1), 0, 1) | 100 | 1.0 | 2735 | 0.91 | 5.69 | 0.168 | 17.9 | 4.3 | 179 |
| clip(N(.5, 1), 0, 1) | 400 | 1.0 | 2735 | 3.21 | 6.09 | 0.175 | 18.4 | 16.8 | 164 |
| clip(N(.5, 1), 0, 1) | 100 | 1.2 | 1899 | 0.66 | 5.50 | 0.153 | 16.3 | 3.0 | 205 |
| clip(N(.5, 1), 0, 1) | 400 | 1.2 | 1899 | 2.22 | 5.94 | 0.171 | 18.2 | 11.7 | 280 |
| clip(N(.5, 1), 0, 1) | 100 | 1.3 | 1618 | 0.57 | 5.50 | 0.156 | 17.0 | 2.6 | 182 |
| clip(N(.5, 1), 0, 1) | 400 | 1.3 | 1618 | 1.89 | 5.96 | 0.169 | 18.0 | 10.0 | 283 |
| clip(N(.5, 1), 0, 1) | 100 | 1.4 | 1395 | 0.77 | 5.63 | 0.173 | 18.4 | 2.2 | 169 |
| clip(N(.5, 1), 0, 1) | 400 | 1.4 | 1395 | 1.66 | 6.10 | 0.185 | 19.5 | 8.6 | 240 |
| clip(N(.5, 1), 0, 1) | 100 | 1.6 | 1068 | 0.39 | 5.86 | 0.186 | 19.8 | 1.7 | 143 |
| clip(N(.5, 1), 0, 1) | 400 | 1.6 | 1068 | 1.28 | 6.32 | 0.181 | 19.0 | 6.6 | 211 |
| clip(N(.5, 1), 0, 1) | 100 | 2.0 | 684 | 0.27 | 5.62 | 0.171 | 18.3 | 1.5 | 145 |
| clip(N(.5, 1), 0, 1) | 400 | 2.0 | 684 | 0.85 | 6.29 | 0.185 | 19.4 | 4.3 | 174 |
| Bernoulli(0.4) | 100 | 0.8 | 3296 | 0.11 | 5.77 | 0.178 | 19.3 | 1.5 | 142 |
| Bernoulli(0.4) | 400 | 0.8 | 3296 | 0.13 | 6.04 | 0.179 | 19.3 | 1.5 | 141 |
| Bernoulli(0.4) | 100 | 1.0 | 2109 | 0.09 | 5.62 | 0.167 | 17.9 | 1.5 | 147 |
| Bernoulli(0.4) | 400 | 1.0 | 2109 | 0.11 | 6.18 | 0.181 | 19.5 | 1.5 | 140 |
| Bernoulli(0.4) | 100 | 1.2 | 1465 | 0.08 | 5.74 | 0.180 | 19.2 | 1.5 | 133 |
| Bernoulli(0.4) | 400 | 1.2 | 1465 | 0.10 | 6.07 | 0.179 | 19.3 | 1.5 | 146 |
| Bernoulli(0.4) | 100 | 1.3 | 1248 | 0.08 | 5.71 | 0.175 | 18.8 | 1.5 | 142 |
| Bernoulli(0.4) | 400 | 1.3 | 1248 | 0.09 | 6.03 | 0.182 | 19.3 | 1.5 | 136 |
| Bernoulli(0.4) | 100 | 1.4 | 1076 | 0.07 | 5.72 | 0.177 | 18.9 | 1.5 | 142 |
| Bernoulli(0.4) | 400 | 1.4 | 1076 | 0.09 | 6.16 | 0.181 | 18.9 | 1.5 | 133 |
| Bernoulli(0.4) | 100 | 1.6 | 824 | 0.07 | 5.63 | 0.168 | 18.1 | 1.5 | 153 |
| Bernoulli(0.4) | 400 | 1.6 | 824 | 0.09 | 6.16 | 0.180 | 19.2 | 1.5 | 145 |
| Bernoulli(0.4) | 100 | 2.0 | 527 | 0.07 | 5.73 | 0.181 | 19.4 | 1.5 | 141 |
| Bernoulli(0.4) | 400 | 2.0 | 527 | 0.08 | 6.24 | 0.177 | 18.9 | 1.5 | 152 |
| Beta(2, 5) | 100 | 0.8 | 31008 | 12.04 | 5.96 | 0.208 | 21.5 | 32.5 | 351 |
| Beta(2, 5) | 400 | 0.8 | 31008 | 40.93 | 6.42 | 0.205 | 20.8 | 32.5 | 156 |
| Beta(2, 5) | 100 | 1.0 | 19845 | 7.13 | 5.62 | 0.168 | 17.8 | 30.8 | 167 |
| Beta(2, 5) | 400 | 1.0 | 19845 | 26.48 | 6.08 | 0.184 | 19.4 | 32.3 | 161 |
| Beta(2, 5) | 100 | 1.2 | 13781 | 4.59 | 5.52 | 0.154 | 16.8 | 21.4 | 177 |
| Beta(2, 5) | 400 | 1.2 | 13781 | 16.23 | 5.99 | 0.177 | 18.1 | 32.3 | 154 |
| Beta(2, 5) | 100 | 1.3 | 11743 | 3.90 | 5.53 | 0.159 | 17.1 | 18.3 | 148 |
| Beta(2, 5) | 400 | 1.3 | 11743 | 13.90 | 6.08 | 0.187 | 19.6 | 32.2 | 209 |
| Beta(2, 5) | 100 | 1.4 | 10125 | 3.35 | 5.59 | 0.166 | 17.6 | 15.7 | 310 |
| Beta(2, 5) | 400 | 1.4 | 10125 | 11.80 | 6.37 | 0.179 | 18.5 | 32.3 | 148 |
| Beta(2, 5) | 100 | 1.6 | 7752 | 2.56 | 5.57 | 0.163 | 17.4 | 12.1 | 262 |
| Beta(2, 5) | 400 | 1.6 | 7752 | 11.64 | 6.10 | 0.170 | 17.9 | 32.2 | 346 |
| Beta(2, 5) | 100 | 2.0 | 4961 | 1.63 | 5.54 | 0.156 | 16.8 | 7.8 | 243 |
| Beta(2, 5) | 400 | 2.0 | 4961 | 5.65 | 6.08 | 0.157 | 16.6 | 30.5 | 182 |

