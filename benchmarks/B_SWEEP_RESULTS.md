# Bootstrap replicate count (B) × privacy level (mu)

**Question.** How does the number of bootstrap replicates B affect coverage,
interval width and cost at different privacy-noise levels? In particular, does
raising B reduce or worsen the overcoverage that the
[mu sweep](MU_SWEEP_RESULTS.md) found at mu=0.3?

**Short answer.** At mu=0.3, raising B makes deconvolution overcoverage
*worse*: coverage rises from 95.0% at B=50 to 100% at B=1000, and the mean
width more than doubles. From B=500 up, deconvolution is wider than the
asymptotic interval. At mu=1, B between 50 and 500 keeps deconvolution near
90% at about the no-noise width. B=1000 starts to overcover (92.3%).

The cause is that the privacy calibration raises per-replicate noise as
√B, while the interval's center, and therefore the width needed for 90%
coverage, does not change with B. The extra replicates do not make up for the
noisier observations.

## Design

| | Value |
| --- | --- |
| Grid | B ∈ {50, 100, 200, 500, 1000} × mu ∈ {0.3, 1.0}; 1,000 trials per cell |
| Fixed | n=2000, alpha=.1, `reference` estimator, seed 20261021, data `clip(Normal(.5, 1), 0, 1)` |
| Noise | recalibrated per B with the existing convention: sigma = 1.125·√B/(n·mu), the paper's asymptotic calibration at the authors' rounded multiplier |

**Random streams.** The original benchmark draws data, resamples and noise from
one stream. Resampling consumes n·B draws, so with a single stream the datasets
after trial 1 would differ at every B. The sweep therefore uses two stream
schemes:

- **Grid (matched).** Every cell uses the original 1,000 datasets. They are
  recovered by replaying the original stream at B=200 (`legacy_datasets`); the
  replay does not depend on mu.
  - Trial *i*'s resampling and noise come from its own stream,
    `SeedSequence([20261021, i])`, which is the same for all (B, mu).
  - Data hashes confirm that all 10 cells saw byte-identical datasets.
  - Each resample uses a different number of draws at each B, so the streams
    are common seeds, not nested resamples.
- **Reproduction (original single stream).** B=200 was also rerun exactly as
  before. Both mu values reproduce the `coverage_mu_sweep.json` summaries
  **exactly** (`matches_mu_sweep: true`), and their datasets equal the replayed
  ones.

The matched B=200 cell differs from the original-stream run only in its
resampling and noise draws:

| mu | Coverage change, asymptotic | Coverage change, deconvolution | Same covered/missed outcome, asymptotic | Same outcome, deconvolution |
| ---: | ---: | ---: | ---: | ---: |
| 0.3 | −0.1 pt | +0.2 pt | 983 / 1000 | 994 / 1000 |
| 1.0 | +0.3 pt | −0.8 pt | 985 / 1000 | 952 / 1000 |

All of these changes are well inside the Clopper–Pearson intervals. This is
why the matched grid shows 88.7% at B=200, mu=1, while the mu sweep showed
89.5%.

## Results

The sampling sd of the mean is .00962, which gives a no-noise
normal-approximation 90% width of .0317. "Noise ratio" below is the
per-replicate noise sd divided by that sampling sd.

| mu | B | Noise sd | Noise ratio | Method | Covered | Coverage | 95% CP interval | Mean width | Width ÷ no-noise |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| 0.3 | 50 | .01326 | 1.38 | Asymptotic | 990 | 99.0% | 98.17–99.52 | .05719 | 1.81 |
| | | | | Deconvolution | 950 | 95.0% | 93.46–96.27 | .03965 | 1.25 |
| 0.3 | 100 | .01875 | 1.95 | Asymptotic | 995 | 99.5% | 98.84–99.84 | .05816 | 1.84 |
| | | | | Deconvolution | 981 | 98.1% | 97.05–98.85 | .04468 | 1.41 |
| 0.3 | 200 | .02652 | 2.76 | Asymptotic | 989 | 98.9% | 98.04–99.45 | .05998 | 1.89 |
| | | | | Deconvolution | 993 | 99.3% | 98.56–99.72 | .05273 | 1.67 |
| 0.3 | 500 | .04193 | 4.36 | Asymptotic | 988 | 98.8% | 97.91–99.38 | .06626 | 2.09 |
| | | | | Deconvolution | 999 | 99.9% | 99.44–100 | .06902 | 2.18 |
| 0.3 | 1000 | .05929 | 6.16 | Asymptotic | 985 | 98.5% | 97.54–99.16 | .07426 | 2.35 |
| | | | | Deconvolution | 1000 | 100.0% | 99.63–100 | .08609 | 2.72 |
| 1.0 | 50 | .00398 | 0.41 | Asymptotic | 984 | 98.4% | 97.41–99.08 | .04675 | 1.48 |
| | | | | Deconvolution | 902 | 90.2% | 88.19–91.97 | .03229 | 1.02 |
| 1.0 | 100 | .00562 | 0.58 | Asymptotic | 982 | 98.2% | 97.17–98.93 | .04445 | 1.40 |
| | | | | Deconvolution | 888 | 88.8% | 86.68–90.69 | .03123 | 0.99 |
| 1.0 | 200 | .00795 | 0.83 | Asymptotic | 979 | 97.9% | 96.81–98.70 | .04332 | 1.37 |
| | | | | Deconvolution | 887 | 88.7% | 86.57–90.60 | .03084 | 0.97 |
| 1.0 | 500 | .01258 | 1.31 | Asymptotic | 979 | 97.9% | 96.81–98.70 | .04308 | 1.36 |
| | | | | Deconvolution | 891 | 89.1% | 87.00–90.96 | .03193 | 1.01 |
| 1.0 | 1000 | .01779 | 1.85 | Asymptotic | 977 | 97.7% | 96.57–98.54 | .04375 | 1.38 |
| | | | | Deconvolution | 923 | 92.3% | 90.47–93.88 | .03445 | 1.09 |

**Convergence and numerical failures:**

- Deconvolution converged in 1000/1000 fits in every cell, a rate of 1.0.
- No interval had a non-finite endpoint, a lower endpoint above the upper one,
  or zero width.
- The asymptotic method's signal-variance bound was clamped to zero in 1, 1, 2,
  5 and 14 trials at mu=0.3 for B = 50…1000, and never at mu=1. That is
  Algorithm 2's designed fallback, not an error, and its frequency rises with
  per-replicate noise.

![Coverage vs. B](figures/b_sweep_coverage.png)
![Width vs. B](figures/b_sweep_width.png)

## Why larger B worsens overcoverage at mu=0.3

**1. The center doesn't change with B; only the width does.** Both intervals
are centered near the average of the B noisy replicates. Its error has two
parts:

- the dataset's sampling error, sd .00962
- averaged privacy noise, sd sigma/√B = 1.125/(n·mu), which is .00187 at
  mu=0.3 and .00056 at mu=1 *for every B*

The measured center-error sd is .0095–.0097 in all 10 cells, for both methods.
The width a centered interval needs for 90% coverage is therefore about .031–.032
everywhere. Coverage differences between cells come entirely from how wide each
method's interval is.

**2. Each method's width grows with the per-replicate noise.** Per-replicate
noise is the noise ratio in the table, which grows as √B.

- **Deconvolution** has to separate a latent spread of about .0096 from
  Gaussian noise of .013 to .059. That is a hard deconvolution problem, and the
  fitted latent distribution comes out too wide: 1.25× the needed width at
  B=50, 2.72× at B=1000.
- **The asymptotic interval** subtracts the noise variance from the replicates'
  sample variance using a one-sided chi-square bound. That bound's slack scales
  with the total variance s²+sigma², so it grows roughly as √B when noise
  dominates.
  - A plug-in version of the formula, with the replicate variance replaced by
    its expectation, predicts widths of .0581, .0588, .0617, .0686 and .0762.
    The measured widths are .0572, .0582, .0600, .0663 and .0743, within 3.5%.
  - Its width sd also roughly doubles, from .0107 to .0191.
  - Its coverage stays near 99% because it was already very conservative.

**3. The trade-off.** More replicates give deconvolution more observations of
the noisy bootstrap distribution, and they do help at a fixed noise ratio. For
example:

| Cell | Noise ratio | Deconvolution width ÷ no-noise |
| --- | ---: | ---: |
| B=500, mu=1 | 1.31 | 1.01 |
| B=50, mu=0.3 | 1.38 | 1.25 |
| B=1000, mu=1 | 1.85 | 1.09 |
| B=100, mu=0.3 | 1.95 | 1.41 |

But the calibration charges for every extra release. At a fixed privacy level,
the noise ratio rises as √B, and along each mu path that effect outweighs the
extra observations. At mu=0.3 the ratio is already 1.38 at B=50, and every
increase in B tested widened the intervals. At mu=1 the ratio stays at 1.31 or
below up to B=500, and deconvolution stays near the no-noise width (0.97–1.02×).
It starts to widen only at B=1000 (ratio 1.85, 1.09×).

![Width inflation vs. noise ratio](figures/b_sweep_width_inflation.png)

**Likely mechanism (not tested here).** The reference estimator builds its
latent support from quantiles and the interquartile range of the *noisy*
observations, and it penalizes the spline coefficients toward zero, which means
a uniform mass over that support. As noise grows, the support widens and the
penalty pulls the fitted latent distribution wider. Varying the penalty and the
support construction at a fixed noise ratio would test this.

**Practical reading for this setting** (n=2000, this distribution):

- At mu=0.3, the smallest B tested (50) gives the best deconvolution intervals:
  95.0% coverage and width .0396, 31% narrower than asymptotic at the same B
  and 25% narrower than deconvolution at B=200.
- At mu=1, B between 50 and 500 is fine. B=1000 widens the intervals and
  overcovers.
- The asymptotic interval is conservative (97.7–99.5%) in every cell.
- These results do not show that smaller B is calibrated in general. Below 50,
  the deconvolution fit has few observations to work with; that range was not
  tested.

## Runtime

Median single-threaded time per trial. Each B pools both mu values (2,000
trials); per-cell values are in the JSON and differ between mu by under 5%.

| B | Release | Deconvolution fit | Asymptotic interval | Sum of medians |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0.40 ms (0.38–0.49) | 5.33 ms (5.07–5.92) | 0.16 ms | 5.9 ms |
| 100 | 0.68 ms (0.65–0.78) | 5.55 ms (5.26–6.21) | 0.17 ms | 6.4 ms |
| 200 | 1.23 ms (1.19–1.34) | 5.75 ms (5.47–6.30) | 0.17 ms | 7.2 ms |
| 500 | 2.89 ms (2.82–3.06) | 6.24 ms (5.88–6.92) | 0.18 ms | 9.3 ms |
| 1000 | 5.63 ms (5.52–5.96) | 6.57 ms (6.26–7.38) | 0.18 ms | 12.4 ms |

Ranges are p10–p90.

- **Release** grows nearly linearly with B, because the clipped-normal data
  uses the `draws` resampler with n·B index draws.
- **The fit** is almost flat (+23% from B=50 to 1000), because its 1,000-point
  grid and 39 observation bins do not depend on B.
- **The asymptotic method** costs only the release plus about 0.17 ms.
- **Overall:** a 20× increase in B raises total cost about 2.1×. The extra
  cost buys wider intervals at mu=0.3.

![Runtime vs. B](figures/b_sweep_runtime.png)

**Timing scope:**

- **Release** is `bootstrap_mean`: validation, clipping, resampling and
  Gaussian noise.
- **Fit** is `deconvolve`: fit and pointwise uncertainty, without the full
  covariance.
- **Asymptotic interval** is `asymptotic_interval`.
- Excluded: data generation, calibration, deconvolution interval extraction,
  startup and file I/O.
- One untimed warmup runs on a separate stream. BLAS and OpenMP are pinned to
  one thread before NumPy loads, verified with threadpoolctl.

**Environment:**

| Item | Value |
| --- | --- |
| Hardware | Apple M4 Pro (14 logical CPUs, 24 GiB) |
| OS | macOS 15.5 |
| Python | CPython 3.11.7 (Anaconda, x86_64 via Rosetta 2) |
| NumPy / SciPy | 1.26.4 / 1.11.4 |
| BLAS | OpenBLAS 0.3.21, 1 thread |

The full environment record is in the JSON. The sweep, including both
reproduction runs, took 102.8 s wall-clock.

**Comparing with the mu sweep's timings.** The B=200 release median here
(1.23 ms) is lower than in the mu sweep (2.21–2.24 ms, measured 2026-12-10).
A same-session check ran 300 trials in each stream mode and gave 1.25 ms
(original stream) and 1.26 ms (matched), so the stream scheme is not the cause.
The difference comes from session conditions such as CPU power state and
background load. Compare timings only within a single run.

## Limits

- Results cover one distribution, one n, two mu values and five B values.
  Coverage is empirical for this setting. It is not a finite-sample coverage or
  privacy guarantee, and the calibration is the paper's asymptotic one.
- Shared datasets and seeds make the trends smooth. The points are correlated,
  not independent replications.
- The mechanism for deconvolution's over-dispersion is a hypothesis.
- A converged optimizer does not certify an interval.

## Files and reproduction

- [coverage_b_sweep.json](coverage_b_sweep.json): per-cell summaries, counts,
  diagnostics, center/width analysis, the asymptotic plug-in width, timing,
  environment and reproduction checks.
- `coverage_b_sweep_trials.csv` (written by the script; not committed): raw per-trial
  endpoints, convergence and stage timings (10,000 rows).
- [figures/](figures/): the `b_sweep_*.png` plots above.

From the repository root (plotting needs matplotlib):

```powershell
python -m benchmarks.coverage_b_sweep --trials 1000     # optional: --replicates 50 100 ... --mu 0.3 1
python -m benchmarks.plot_coverage_b_sweep
# Single cell with matched datasets, without touching the baseline JSON:
python -m benchmarks.coverage --trials 1000 --replicates 500 --mu 0.3 --matched-datasets --output <file>
```

`coverage.py` without `--matched-datasets` keeps the original single stream.
At `--replicates 200` that reproduces earlier results; at other B its datasets
differ from the original ones after trial 1.

Follow-up: [sample-size (n) sweep](N_SWEEP_RESULTS.md). Larger n lowers the noise ratio without the √B cost and restores near-nominal coverage at mu=0.3 when n ≳ 45·B.
