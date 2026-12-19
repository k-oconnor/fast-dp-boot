# Coverage across privacy levels (mu sweep)

The matched coverage experiment ([coverage.py](coverage.py),
[matched_coverage.json](matched_coverage.json)) was run at a single privacy
level. This sweep varies only mu. Everything else stays at the reference settings.

| Fixed | Value |
| --- | --- |
| Data | `clip(Normal(.5, 1), 0, 1)`, true mean exactly .5 |
| n / B / alpha | 2000 / 200 / .1 (nominal 90% intervals) |
| Model | `reference` (default `deconvolve`, authors' 1.125 noise multiplier) |
| Noise sd | sigma = 1.125·sqrt(B)/(n·mu) |
| Seed | 20261021, the same at every mu |
| Trials | 1,000 per mu |

Because the seed is shared, every mu sees the same 1,000 datasets, bootstrap
resamples and standard-normal noise draws. Only the noise scale changes, so
differences between mu levels are paired comparisons, not independent samples.

## Results

For reference, the sampling sd of the mean at n=2000 is about .0096. A
noise-free normal-approximation 90% interval would be .0317 wide.

| mu | Noise sd | Noise / sampling sd | Method | Covered | Coverage | 95% Clopper–Pearson | Mean width |
| ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |
| 0.3 | .02652 | 2.75 | Asymptotic | 990 | 99.0% | 98.17–99.52% | .06090 |
| | | | Deconvolution | 991 | 99.1% | 98.30–99.59% | .05294 |
| 1.0 | .00795 | 0.83 | Asymptotic | 976 | 97.6% | 96.45–98.46% | .04342 |
| | | | Deconvolution | 895 | 89.5% | 87.43–91.33% | .03095 |
| 3.0 | .00265 | 0.28 | Asymptotic | 970 | 97.0% | 95.74–97.97% | .04140 |
| | | | Deconvolution | 902 | 90.2% | 88.19–91.97% | .03167 |

**Convergence and numerical failures:** deconvolution converged in 1000/1000
fits at every mu. No interval at any mu had a non-finite endpoint, a lower
endpoint above the upper one, or zero width. At mu=0.3, the asymptotic method's
signal-variance bound was clamped to zero in 3 of 1000 trials. That is
Algorithm 2's designed fallback, not an error: the interval then reflects noise
variance alone. Those three intervals still covered or missed the mean in the
usual way.

The mu=1.0 summary, run single-threaded inside the sweep, is identical to the
checked-in `matched_coverage.json`. Running `python -m benchmarks.coverage
--trials 1000` with the default mu, or with an explicit `--mu 1.0`, also
reproduces that file byte for byte.

![Coverage vs. mu](figures/coverage_vs_mu.png)
![Mean width vs. mu](figures/width_vs_mu.png)

## Interpretation

**Moderate and low noise (mu = 1, 3).** Deconvolution stays at the 90% target.
Both intervals contain .9, and the method is about as wide as the noise-free
benchmark (.0310 and .0317 vs .0317). It is narrower than the asymptotic
interval in every one of the 2,000 paired trials, at about 71–77% of its width.
The asymptotic interval stays conservative (97–98%) even as noise disappears.
That is by construction: it splits alpha (omega = alpha/2) and uses a one-sided
chi-square bound on the variance, so its width tends to about .041, not .032.

**High noise (mu = 0.3).** Here the noise sd is 2.75 times the sampling sd.
Deconvolution does not undercover. It becomes *conservative*, at 99.1%, and its
mean width .0529 is 1.67 times the noise-free width. The asymptotic interval is
also conservative, at 99.0%. Deconvolution keeps a smaller width advantage: its
mean width is 87% of the asymptotic one, and it is narrower in 829 of 1000
paired trials, compared with 1000 of 1000 at mu ≥ 1. The asymptotic width is
much more variable at this level (sd .0129 vs .0046 for deconvolution).

So deconvolution keeps its width advantage as noise rises, but the advantage
narrows. It also stops being *calibrated*: it moves from about 90% to about
99%. It does not move toward undercoverage. The likely cause is that with B=200
noisy replicates and noise dominating, the penalized deconvolution recovers an
over-dispersed latent distribution. This explanation has not been tested here.

## Runtime

Medians over 1,000 trials per mu, with BLAS and OpenMP pinned to one thread
(`OPENBLAS_NUM_THREADS=1` etc., verified with threadpoolctl):

| mu | Release median (p10–p90) | Fit median (p10–p90) |
| ---: | ---: | ---: |
| 0.3 | 2.21 ms (2.13–2.40) | 5.82 ms (5.63–6.33) |
| 1.0 | 2.24 ms (2.15–2.40) | 5.79 ms (5.50–6.19) |
| 3.0 | 2.23 ms (2.15–2.40) | 5.71 ms (5.44–6.20) |

- **Release** is `bootstrap_mean`: validation, clipping, unique aggregation,
  resampling of B=200 means, and Gaussian noise.
- **Fit** is `deconvolve` with default settings: reference model fit and
  pointwise uncertainty. It does not include the full covariance or interval
  extraction.
- Excluded: data generation, calibration, the asymptotic interval, startup,
  file I/O.
- One untimed warmup on a separate random stream runs first, so the seeded
  stream is unchanged.

Runtime does not depend on mu.

The complete sweep of 3,000 trials took 26.0 s wall-clock, with 25.3 s user and
0.4 s system CPU time. For comparison, an earlier 1,000-trial `coverage.py` run
with OpenBLAS at its default 14 threads took 10.44 s, with 24.2 s user and
91.7 s system CPU time. That pattern points to threads busy-waiting on very
small matrix operations, so one thread is the better setting for this
workload. Numerical results were identical either way.

These timings are not comparable with the Windows measurements in
[MATCHED_RESULTS.md](MATCHED_RESULTS.md) (9.66 ms median per fit): the hardware,
operating system, BLAS and Python build all differ. Here, Python ran as an
x86_64 build under Rosetta 2 translation on Apple silicon, which is likely
slower than a native arm64 build.

**Environment:**

| Item | Value |
| --- | --- |
| Hardware | Apple M4 Pro (14 logical CPUs, 24 GiB) |
| OS | macOS 15.5 |
| Python | CPython 3.11.7 (Anaconda, x86_64 via Rosetta 2) |
| NumPy | 1.26.4 |
| SciPy | 1.11.4 |
| BLAS | OpenBLAS 0.3.21, pinned to 1 thread |

The full environment record is in the JSON.

## Limits

- This is one synthetic distribution, one n and one B, and three mu levels.
  Coverage is empirical and is not a finite-sample coverage or privacy
  guarantee. The calibration is the paper's asymptotic one.
- Shared random draws make the trend across mu smooth. A different seed would
  move each point within roughly its Clopper–Pearson interval.
- A converged optimizer does not certify an interval.

## Files and reproduction

- [coverage_mu_sweep.json](coverage_mu_sweep.json): per-mu summaries, counts,
  diagnostics, timing statistics and environment.
- `coverage_mu_sweep_trials.csv` (written by the script; not committed): raw
  per-trial endpoints, convergence and stage timings (3,000 rows).
- [figures/](figures/): the two plots above.

From the repository root (plotting needs matplotlib, which is not a package
dependency):

```powershell
python -m benchmarks.coverage_mu_sweep --trials 1000      # optional: --mu 0.3 1 3
python -m benchmarks.plot_coverage_mu_sweep
python -m benchmarks.coverage --trials 1000 --mu 0.3 --output <file>
```

`coverage.py` still writes to `benchmarks/matched_coverage.json` by default.
Pass `--output` when trying other mu values, so the baseline is not overwritten.

Follow-up: [replicate-count (B) sweep](B_SWEEP_RESULTS.md). It varies B at mu=0.3 and 1.0 and explains why larger B worsens the mu=0.3 overcoverage.
