# Sample size (n) × replicates (B) × privacy level (mu)

**Question.** Can a larger sample size counter the deconvolution overcoverage
seen under stronger privacy noise (the [mu](MU_SWEEP_RESULTS.md) and
[B](B_SWEEP_RESULTS.md) sweeps)?

**Short answer: yes, when n is large relative to B/mu².**

- At mu=0.3 and n=10,000, deconvolution covers 89.3% at B=50 and 90.6% at
  B=200. Both are within sampling error of 90%.
- Its width advantage returns: it is 33% and 29% narrower than the asymptotic
  interval, compared with 12% narrower at B=200, n=2000 and *wider* at B=500,
  n=2000.
- B=500 at n=10,000 still overcovers (94.6%).

What decides the outcome is the noise ratio

> r = per-replicate noise sd ÷ sampling sd of the mean = 1.125·√B / (√n · mu · σₓ),

with σₓ = .4303 for this data.

- All 9 cells with r ≤ 1.31 are near nominal: 88.7–90.6%, and every 95%
  interval contains 90%.
- All 9 cells with r ≥ 1.38 overcover: 93.9–100%, and every interval excludes
  90%.

For this setting, keeping r ≤ 1.3 means **n ≳ 4.05·B/mu²**: about 45·B at
mu=0.3, and about 4·B at mu=1. That threshold is fitted to this grid, not
derived.

**Follow-up:** an [independent validation](VALIDATION_RESULTS.md) on new seeds and
distributions found that the r ≤ 1.3 rule is right in 30 of 42 cells, and that the
threshold rises with B.

## Design

| | Value |
| --- | --- |
| Grid | n ∈ {500, 2000, 10000} × B ∈ {50, 200, 500} × mu ∈ {0.3, 1.0}; 1,000 trials per cell |
| Fixed | alpha=.1, `reference` estimator, seed 20261021, data `clip(Normal(.5, 1), 0, 1)` on public bounds (0, 1) |
| Calibration | recalibrated per cell with the existing convention: sensitivity 1/n, noise sd = 1.125·√B/(n·mu) (paper asymptotic calibration, authors' rounded multiplier) |

**Random streams.**

- **Datasets.** For each n, every cell uses the datasets that the original
  single-stream benchmark generates at that n. These are recovered by
  replaying that stream at B=200 (`iter_legacy_datasets`), one dataset at a
  time.
  - At n=2000 these are the datasets of all earlier results.
  - At n=500 and n=10,000 they are what `coverage.py --n <n>` would generate.
  - The seed is the same for every n, so trial 1's datasets share their
    leading draws across n. Later trials don't.
- **Resampling and noise.** Trial *i* draws from `SeedSequence([seed, i])`,
  shared by every (n, B, mu), exactly as in the B sweep.

**Compatibility checks (all pass):**

| Check | Result |
| --- | --- |
| Datasets byte-identical across all 6 cells within each n | ✓ for n = 500, 2000, 10000 |
| n=2000 cells (B ∈ {50, 200, 500} × both mu) equal `coverage_b_sweep.json` | ✓ 6/6 summaries identical |
| Original single stream, n=2000, B=200, equals `coverage_mu_sweep.json` | ✓ mu=0.3 and mu=1 |
| The n=2000 grid uses those original datasets | ✓ |
| `python -m benchmarks.coverage --trials 1000` (defaults) equals `matched_coverage.json` | ✓ byte-identical |

**Measurement.** Each cell runs in its own sequential worker process, so that
peak memory is per cell. BLAS and OpenMP are pinned to one thread, verified
with threadpoolctl.

## Coverage and width

The sampling sd of the mean is σₓ/√n, which is .0192, .0096 and .0043 for n =
500, 2000 and 10,000. The no-noise 90% width (2·1.645·σₓ/√n) is .0633, .0317
and .0142.

| n | mu | B | Noise sd | r | Asymptotic coverage [95% CP] | Deconvolution coverage [95% CP] | Width: asymptotic / deconvolution | Deconv. ÷ no-noise | Deconv. ÷ asymptotic |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| 500 | 0.3 | 50 | .05303 | 2.76 | 98.2% [97.2–98.9] | 99.7% [99.1–99.9] | .1640 / .1314 | 2.08 | 0.80 |
| 500 | 0.3 | 200 | .10607 | 5.51 | 98.1% [97.0–98.9] | 100.0% [99.6–100] | .1912 / .1966 | 3.11 | 1.03 |
| 500 | 0.3 | 500 | .16771 | 8.72 | 98.0% [96.9–98.8] | 100.0% [99.6–100] | .2244 / .2666 | 4.21 | 1.19 |
| 500 | 1.0 | 50 | .01591 | 0.83 | 99.1% [98.3–99.6] | **89.0%** [86.9–90.9] | .1002 / .0661 | 1.05 | 0.66 |
| 500 | 1.0 | 200 | .03182 | 1.65 | 98.0% [96.9–98.8] | 93.9% [92.2–95.3] | .0979 / .0739 | 1.17 | 0.75 |
| 500 | 1.0 | 500 | .05031 | 2.61 | 98.1% [97.0–98.9] | 98.1% [97.0–98.9] | .1023 / .0900 | 1.42 | 0.88 |
| 2000 | 0.3 | 50 | .01326 | 1.38 | 99.0% [98.2–99.5] | 95.0% [93.5–96.3] | .0572 / .0396 | 1.25 | 0.69 |
| 2000 | 0.3 | 200 | .02652 | 2.76 | 98.9% [98.0–99.4] | 99.3% [98.6–99.7] | .0600 / .0527 | 1.67 | 0.88 |
| 2000 | 0.3 | 500 | .04193 | 4.36 | 98.8% [97.9–99.4] | 99.9% [99.4–100] | .0663 / .0690 | 2.18 | 1.04 |
| 2000 | 1.0 | 50 | .00398 | 0.41 | 98.4% [97.4–99.1] | **90.2%** [88.2–92.0] | .0468 / .0323 | 1.02 | 0.69 |
| 2000 | 1.0 | 200 | .00795 | 0.83 | 97.9% [96.8–98.7] | **88.7%** [86.6–90.6] | .0433 / .0308 | 0.97 | 0.71 |
| 2000 | 1.0 | 500 | .01258 | 1.31 | 97.9% [96.8–98.7] | **89.1%** [87.0–91.0] | .0431 / .0319 | 1.01 | 0.74 |
| 10000 | 0.3 | 50 | .00265 | 0.62 | 97.7% [96.6–98.5] | **89.3%** [87.2–91.1] | .0215 / .0144 | 1.02 | 0.67 |
| 10000 | 0.3 | 200 | .00530 | 1.23 | 97.7% [96.6–98.5] | **90.6%** [88.6–92.3] | .0206 / .0147 | 1.04 | 0.71 |
| 10000 | 0.3 | 500 | .00839 | 1.95 | 97.7% [96.6–98.5] | 94.6% [93.0–95.9] | .0209 / .0166 | 1.17 | 0.80 |
| 10000 | 1.0 | 50 | .00080 | 0.18 | 97.7% [96.6–98.5] | **89.3%** [87.2–91.1] | .0204 / .0146 | 1.03 | 0.71 |
| 10000 | 1.0 | 200 | .00159 | 0.37 | 97.3% [96.1–98.2] | **90.0%** [88.0–91.8] | .0186 / .0141 | 1.00 | 0.76 |
| 10000 | 1.0 | 500 | .00252 | 0.58 | 96.9% [95.6–97.9] | **89.9%** [87.9–91.7] | .0181 / .0140 | 0.99 | 0.77 |

Bold marks deconvolution cells whose 95% interval contains 90%. Covered counts
are coverage × 1000.

**Convergence and numerical failures:**

- Deconvolution converged in 1000/1000 fits in all 18 cells.
- No interval had a non-finite endpoint, a lower endpoint above the upper one,
  or zero width.
- The asymptotic method's signal-variance bound was clamped to zero in 12, 24
  and 32 trials at n=500, mu=0.3 (B = 50, 200, 500); 1, 2 and 5 at n=2000,
  mu=0.3; and never elsewhere. That is Algorithm 2's designed fallback, not an
  error, and it appears where noise dominates.

![Coverage heatmap](figures/n_sweep_coverage_heatmap.png)
![Width heatmap](figures/n_sweep_width_heatmap.png)

## How n, B and mu interact

1. **The three factors mostly act through one quantity, r ∝ √B/(√n·mu).**
   - Multiplying n by 4 halves r, the same as doubling mu.
   - The center error stays at about the sampling sd in every cell (0.99–1.10×;
     the averaged noise adds a little at n=500, mu=0.3). So whether an interval
     covers is decided by its width, as in the B sweep.
   - Deconvolution's width tracks the no-noise width (0.97–1.05×) until r
     passes about 1.3, then inflates quickly: 1.17× at r=1.65, 2.08× at r=2.76,
     4.21× at r=8.72.

2. **At equal r, larger B is better.** Cells with nearly the same r show it:

   | r | B | n | mu | Coverage | Deconv. ÷ no-noise |
   | ---: | ---: | ---: | ---: | ---: | ---: |
   | 2.61 | 500 | 500 | 1 | 98.1% | 1.42 |
   | 2.76 | 200 | 2000 | 0.3 | 99.3% | 1.67 |
   | 2.76 | 50 | 500 | 0.3 | 99.7% | 2.08 |
   | 1.95 | 500 | 10000 | 0.3 | 94.6% | 1.17 |
   | 1.95 | 100 | 2000 | 0.3 | 98.1% | 1.41 (B sweep) |

   More replicates give the deconvolution more observations. But at a fixed n
   and mu, raising B also raises r as √B, and in this grid that effect wins.
   Raising n lowers r *without* that cost. That's why larger n helps where
   larger B did not.

3. **Does larger n restore near-nominal coverage at mu=0.3?** Yes, for B ≤ 200
   at n=10,000, where r is 0.62 and 1.23. Not yet for B=500 (r=1.95, 94.6%).
   The rule n ≳ 4.05·B/mu² predicts every cell in the grid:

   | mu | B | n needed (r ≤ 1.3) | Predicted at n = 500 / 2000 / 10000 | Observed |
   | ---: | ---: | ---: | --- | --- |
   | 0.3 | 50 | ~2,250 | over / just over / ok | 99.7 / 95.0 / 89.3 |
   | 0.3 | 200 | ~9,000 | over / over / ok | 100 / 99.3 / 90.6 |
   | 0.3 | 500 | ~22,500 | over / over / over | 100 / 99.9 / 94.6 |
   | 1.0 | 50 | ~200 | ok / ok / ok | 89.0 / 90.2 / 89.3 |
   | 1.0 | 200 | ~810 | over / ok / ok | 93.9 / 88.7 / 90.0 |
   | 1.0 | 500 | ~2,020 | over / borderline / ok | 98.1 / 89.1 / 89.9 |

4. **Does the width advantage return?** Yes. In every near-nominal cell,
   deconvolution is 23–34% narrower than the asymptotic interval (ratio
   0.66–0.77). At n=10,000 and mu=0.3 the ratio is 0.67 at B=50, 0.71 at B=200
   and 0.80 at B=500. In the strongly noise-dominated cells it is lost: 1.03 at
   n=500, B=200 and 1.19 at n=500, B=500.

5. **The asymptotic interval** stays conservative everywhere: 96.9–99.1%, and
   1.28–3.55× the no-noise width. Even with little noise (n=10,000, mu=1) it
   is about 1.3–1.4× wider than needed, because of its alpha split and
   one-sided variance bound.

![All cells against r](figures/n_sweep_noise_ratio.png)

**Caveats on the rule.**

- The 1.3 threshold is the gap between the largest near-nominal r (1.31) and
  the smallest overcovering r (1.38) in this grid. It is not a derived
  constant, and point 2 shows B also matters near it.
- σₓ is specific to this data distribution.
- Large r leads to overcoverage (conservative), not undercoverage, everywhere
  tested.

## Runtime and memory

Median single-threaded time per trial, as the mean of the two mu cells:

| n | B | Release | Deconv. fit | Asymptotic interval | Deconv. interval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 50 | 0.12 ms | 5.35 ms | 0.17 ms | 0.018 ms |
| 500 | 200 | 0.33 ms | 5.95 ms | 0.18 ms | 0.019 ms |
| 500 | 500 | 0.75 ms | 6.32 ms | 0.18 ms | 0.019 ms |
| 2000 | 50 | 0.35 ms | 5.29 ms | 0.16 ms | 0.017 ms |
| 2000 | 200 | 1.19 ms | 5.61 ms | 0.16 ms | 0.016 ms |
| 2000 | 500 | 3.28 ms | 6.23 ms | 0.18 ms | 0.018 ms |
| 10000 | 50 | 1.73 ms | 5.44 ms | 0.18 ms | 0.018 ms |
| 10000 | 200 | 5.90 ms | 5.98 ms | 0.19 ms | 0.020 ms |
| 10000 | 500 | 14.62 ms | 6.28 ms | 0.20 ms | 0.020 ms |

- **Release** scales with n·B: the clipped-normal data uses the `draws`
  resampler, which makes n·B index draws.
- **The deconvolution fit** is 5.3–6.3 ms regardless of n, because its grid
  (1,000 points) and bins (39) are fixed. It rises slightly with B.
- **Interval extraction** costs under 0.2 ms for either method.
- At n=10,000, B=500, the release takes over 2× as long as the fit.
- **Variability:** cells that do the same work vary by up to about 30%
  between workers. For example, n=2000, B=500 release took 3.73 ms vs 2.83 ms
  in its two mu cells.

| n | B | Traced peak per trial | Process peak RSS (max over mu) |
| ---: | ---: | ---: | ---: |
| 500 | 50 / 200 / 500 | 1.5 / 1.6 / 3.9 MiB | 191 / 153 / 221 MiB |
| 2000 | 50 / 200 / 500 | 1.6 / 6.2 / 15.4 MiB | 246 / 243 / 368 MiB |
| 10000 | 50 / 200 / 500 | 7.8 / 30.7 / 32.1 MiB | 275 / 169 / 313 MiB |

- **Traced peak per trial** (tracemalloc, one release, fit and both intervals)
  is the memory the algorithm needs. It is about 16·n·B bytes (int64 indices
  plus gathered float64 values) and is capped near 32 MiB by
  `bootstrap_mean`'s default `memory_bytes` scratch budget (n=10,000,
  B=500 is tiled). Otherwise it is about 1.5 MiB, mostly the deconvolution
  model.
- **Process peak RSS** includes about 81 MiB of Python, NumPy and SciPy after
  imports, plus memory the allocator keeps after it is freed.
  - It is not monotone in n or B, and it should not be read as algorithmic
    cost.
  - A separate check at n=2000, B=500 found no leak. Traced memory stayed under
    13 MiB throughout and returned to 0.06 MiB after garbage collection. RSS
    rose to about 290 MiB within the first ~200 trials and then plateaued.

![Cost heatmap](figures/n_sweep_cost_heatmap.png)

**Timing and memory scope:**

- **Release** is `bootstrap_mean`.
- **Fit** is `deconvolve` (pointwise uncertainty, no full covariance).
- **Intervals** are `asymptotic_interval` and `fit.interval`.
- Excluded: data generation and replay, calibration, startup and file I/O.
- One untimed warmup per worker.

**Environment:**

| Item | Value |
| --- | --- |
| Hardware | Apple M4 Pro (14 logical CPUs, 24 GiB) |
| OS | macOS 15.5 |
| Python | CPython 3.11.7 (Anaconda, x86_64 via Rosetta 2, likely slower than native arm64) |
| NumPy / SciPy | 1.26.4 / 1.11.4 |
| BLAS | OpenBLAS 0.3.21, 1 thread |

The sweep, including the baseline reruns, took 245.5 s wall-clock.

## Limits

- Results cover one distribution, two mu values, three B values and three n
  values. Coverage is empirical for this setting and is not a finite-sample
  coverage or privacy guarantee. The calibration is the paper's asymptotic
  one.
- Cells share datasets within each n and share seeds across cells. Points are
  correlated, not independent replications.
- The r ≤ 1.3 rule is empirical. It is untested for other data, other
  estimator settings, or B outside 50–1000.
- A converged optimizer does not certify an interval.

## Files and reproduction

- [coverage_n_sweep.json](coverage_n_sweep.json): per-cell summaries, counts,
  diagnostics, center/width analysis, timing, memory, dataset hashes,
  compatibility checks and environment.
- `coverage_n_sweep_trials.csv` (written by the script; not committed): raw per-trial
  endpoints, convergence and stage timings (18,000 rows).
- [figures/](figures/): the `n_sweep_*.png` plots above.

From the repository root (plotting needs matplotlib):

```powershell
python -m benchmarks.coverage_n_sweep --trials 1000   # optional: --n ... --replicates ... --mu ...
python -m benchmarks.plot_coverage_n_sweep
# One cell with matched datasets, without touching the baseline JSON:
python -m benchmarks.coverage --trials 1000 --n 10000 --replicates 200 --mu 0.3 --matched-datasets --output <file>
```
