# Fast DP Boot

![Fast DP Boot: a winged, rocket-powered boot](pic/the_boot.jpg)

`fast-dp-boot` is a scalable differentially private bootstrap library. The Python
import is `dp_boot`.

An implementation of Wang, Cheng, and Awan's
[Differentially Private Bootstrap](https://arxiv.org/abs/2210.06140) in Python,
with optional Rust sampling kernels. Validated
against [the authors' source](https://github.com/Zhanyu-Wang/Differentially_Private_Bootstrap)
at commit `fd001561ed338d47143c94b995f4d47478ab9eb0`.

The matched single-worker pipeline runs **28.0x faster than the authors' R
implementation** locally on the clipped-normal workload at n=10,000 and B=2,000.
An interleaved comparison across 20 shared datasets measured:

| Implementation | Median full pipeline | Speedup over R |
| --- | ---: | ---: |
| Authors' R implementation | 1.720 s | 1.0x |
| Python with NumPy sampling | 61.74 ms | 27.9x |
| Python with Rust sampling | 61.46 ms | 28.0x |

Both Python backends are effectively tied on this workload. NumPy remains the
default; Rust implements sampling only, while calibration, Gaussian noise and
inference remain in Python. Timings include bootstrap sampling, Gaussian noise,
deconvolution, uncertainty statistics and eager full covariance output. They
exclude process startup, file I/O, plotting and experiment orchestration.
See the [three-way comparison](benchmarks/RUST_RESULTS.md) for settings,
validation, limitations and [raw results](benchmarks/matched_rust_pipeline.json).

On 100 identical private releases, the deconvolved CI endpoints match R within
5.6e-16. A separate 1,000-trial simulation achieved 89.5% coverage for nominal
90% intervals. Full methods, limits and raw results are in
[the matched comparison report](benchmarks/MATCHED_RESULTS.md).
At mu=3 it stayed near 90% (90.2%). At mu=.3, where noise dominates, it became
conservative (99.1%) and its width advantage narrowed; see
[the privacy-level sweep](benchmarks/MU_SWEEP_RESULTS.md). Raising B makes this
worse because calibrated per-replicate noise grows as sqrt(B). At mu=.3, coverage
went from 95.0% at B=50 to 100% at B=1000. See
[the replicate-count sweep](benchmarks/B_SWEEP_RESULTS.md). A diagnostic that holds
the per-replicate noise at its B=200 value instead reverses this: width fell 34%
from B=50 to B=1000. See [the fixed-noise diagnostic](benchmarks/FIXED_NOISE_RESULTS.md). Larger n does help.
At mu=.3 and n=10,000, coverage was 89.3% (B=50) and 90.6% (B=200), with
deconvolution about 30% narrower than Algorithm 2. Near-nominal cells had
noise-to-sampling ratio 1.125*sqrt(B)/(sqrt(n)*mu*sd(x)) <= 1.3; see
[the sample-size sweep](benchmarks/N_SWEEP_RESULTS.md).
On new seeds and three distributions (clipped normal, Bernoulli(0.4),
Beta(2,5)), that rule classified 30 of 42 cells correctly. Distribution barely
mattered at fixed ratio, but larger B tolerated a higher ratio; see
[the noise-ratio validation](benchmarks/VALIDATION_RESULTS.md).
A held-out test with rules frozen in advance (79 new configurations, 157,000
trials) confirmed that B matters at fixed ratio while mu does not. A width model in
both the ratio and B predicted coverage within about 1 point.

**Benchmark report.** All coverage, validation, throughput, scaling and memory
results, with reproduction commands, are collected in
[the final benchmark report](benchmarks/FINAL_BENCHMARK_REPORT.md); a short
overview is in [the progress summary](benchmarks/PROGRESS_SUMMARY.md).

## Install and use

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
```

```python
import numpy as np
from dp_boot import (
    bootstrap_mean, profile_calibration, asymptotic_interval, deconvolve,
)

# Synthetic input; n and clipping bounds are public and fixed.
x = np.random.default_rng(42).binomial(1, .4, 10_000)
b = 256
calibration = profile_calibration(
    len(x), sensitivity=1/len(x), replicates=b, epsilon=1., delta=1e-6,
)
release = bootstrap_mean(
    x, bounds=(0, 1), replicates=b, calibration=calibration,
    memory_bytes=8*1024**2,
)
print(asymptotic_interval(release, alpha=.1))
fit = deconvolve(release)
if fit.converged:
    print(fit.interval(alpha=.1))
    print(fit.standard_error, fit.cdf_standard_error)
# Optional O(M^2) output; default pointwise statistics avoid this allocation:
# covariance = fit.mass_covariance
```

`deconvolve` now uses the authors' model and defaults: standardized observations,
1,000-point quantile/IQR support, canonical natural-spline basis of dimension
five, 39 integrated normal observation bins, coefficient-norm penalty .1,
and the same outer grid interval brackets. An analytic-Hessian optimizer fits
the model. Low-rank derivatives produce pointwise standard errors and bias
without the large covariance operations in R. Golden tests cover the fitted
mass, CDF, standard errors, bias and optional full covariance.

The older, statistically different FFT/spline approximation is available as
`deconvolve_fft`, explicitly experimental. Version 0.2 changes the default
estimator; its tuning arguments are `grid_size`, `spline_degree`, `penalty`,
`observation_edges` and `maxiter`. The earlier `spline_knots` argument belongs
to `deconvolve_fft` only.

## Exact bootstrap kernels

* `bootstrap_mean(..., method="auto")` compresses repeated values into exact
  multinomial counts when useful. Otherwise it uses tiled draws. Count sampling
  costs O(BK) after unique-value preprocessing, versus O(Bn) for direct draws.
* `bootstrap_mean_from_counts(values, counts, ...)` consumes a confidential
  frequency table without expanding records or repeating aggregation.
* `bootstrap_statistic(data, statistic, ...)` accepts a scalar/vector statistic
  with caller-established global joint L2 sensitivity. It keeps one resample
  in memory; regression adapters are not supplied automatically.

Sampling remains Efron's bootstrap with replacement: no continuous-value
binning, Poisson approximation or Gaussian bootstrap approximation is used.
For raw means, `memory_bytes` bounds principal sampling arrays, excluding
input, clipping/unique preprocessing, output, small reduction arrays and library
workspaces. Total memory is O(n+B+budget), not strictly the budget. Set
`method="draws"` to skip unique preprocessing for a known continuous workload.

### Optional Rust sampling backend

With a Rust toolchain and a native linker installed, build the separate extension:

```powershell
python -m pip install ./rust
python -m pytest -q
```

Pass `backend="rust"` to `bootstrap_mean` or `bootstrap_mean_from_counts`:

```python
release = bootstrap_mean(
    x, bounds=(0, 1), replicates=b, calibration=calibration, backend="rust",
)
```

The default remains `backend="numpy"`; installing the core package never needs
Rust. The native backend supplies direct row draws and exact multinomial count
sampling via conditional binomials. Python still validates calibration, clips
inputs, adds Gaussian noise, and performs inference/accounting. The generic
`bootstrap_statistic` callback remains a Python implementation.

Rust uses a ChaCha20 stream seeded from 32 bytes of the supplied NumPy generator.
Seeds reproduce within a backend/build, not across backends or dependency
versions. Explicit seeds remain for experiments only. Native bindings copy input
arrays before releasing the GIL; these O(n) or O(K) copies, output, and unique
preprocessing are outside the sampling scratch budget. Direct draws use constant
sampling scratch space; count sampling uses O(K). Rust frequency-table totals
are limited to 2**53 so integer counts remain representable in binary64.

A local 20-repeat comparison found faster continuous-data sampling but slower
small-support count sampling. A separate, interleaved comparison on the original
R workload found both Python backends effectively tied under the same 8 MiB
sampling budget, as shown above. See
[Rust results and scope](benchmarks/RUST_RESULTS.md) for timings and reproduction.
The standalone Rust crate exposes noiseless
sampling kernels; they must stay inside the confidential computation boundary.

## Privacy calibration and accounting

The contract is fixed public n, replace-one adjacency, valid global L2
sensitivity and independent ideal Gaussian randomness. Means clip to supplied
public bounds and check sensitivity >= (upper-lower)/n. Calibrations are bound
to B and, for the finite bound, n. Additional releases consume additional
privacy budget. Statistics, bounds and sampling parameters must not be chosen
from confidential data without appropriate separate accounting.

`profile_calibration` is the recommended finite calibration. It returns the
smallest sigma, to a relative tolerance, whose Proposition 14 upper profile
(below) gives delta(epsilon) <= delta, and records that bound at the calibrated
epsilon only. At n=100,000, epsilon=1, delta=1e-6 it needs about 5% more noise
than the paper's asymptotic rule with a fine loss step; the default step, limited
by `max_fft_points`, adds about 2% at B=100 and 8.5% at B=400. Floating-point
error in the accountant is not certified.

`finite_calibration` gives a simpler, more conservative finite (epsilon,delta)
alternative, about 9.5 times the noise in the same setting. For the changed row K~Binomial(n,1/n),
choose k with B*Pr(K>k) <= delta/2. Condition on all B multiplicities <= k:
each paired statistic differs by at most k*Delta, and independent Gaussian
composition is k*Delta*sqrt(B)/sigma-GDP. This event depends only on sampling
randomness, with the same probability on neighboring datasets. Charge its
complement to delta and solve the exact Gaussian privacy conversion for the
remaining budget. This can require substantially more noise than tight accounting.

The paper's convenient noise rule is explicitly **asymptotic**:

```python
from dp_boot import asymptotic_calibration
calibration = asymptotic_calibration(1/len(x), b, mu=1.)
# sigma = sqrt((2-2/e)*B)*Delta/mu
```

For reproducing the authors' experiment scripts, use their rounded multiplier
1.125 instead of sqrt(2-2/e), as the benchmark drivers do. Neither is a finite
mu-GDP guarantee. Confidence-interval coverage is also an asymptotic/empirical
property; numerical optimizer convergence does not certify coverage.

`bootstrap_privacy_profile` implements the paper's Proposition 14 Gaussian
composition using an analytic privacy-loss CDF and one zero-padded FFT power:

```python
from dp_boot import bootstrap_privacy_profile
profile = bootstrap_privacy_profile(
    len(x), base_mu=(1/len(x))/calibration.sigma, replicates=b,
    epsilons=[.5, 1., 2.], loss_step=.001, max_loss=4.,
)
print(profile.delta_lower, profile.delta)  # discretization bracket
print(profile.discarded_tail_bound, profile.numerical_mass_error)
```

The upper profile rounds losses upward and charges both truncated tails.
Tiny binomial components are grouped conservatively into the worst group n.
The lower/upper bracket describes this dominating pair's discretization, not
the actual privacy cost of an arbitrary mechanism. In exact arithmetic the
rounding slack is at most B*loss_step on epsilon outside charged tails.
Composition costs O(BJ log(BJ)); epsilon queries use cumulative tail recurrences.
An explicit FFT-size guard prevents accidental oversized allocations.

Independent continuous two-release integration checks fall within these
brackets. Segment-exact integration of the upstream interpolated density also
points to numerical reference quadrature/interpolation as the source of its
original .003 discrepancy. See the report for details.
Floating-point errors remain uncertified; mass error is a diagnostic, not a
rigorous error bound. The finite multiplicity calibration remains separate.

This is research software. NumPy randomness and floating-point noise sampling
are not audited as a hardened DP release system. Explicit seeds are for
experiments, not confidential releases with fixed or disclosed randomness.
Do not publish internal support sizes or timings as privacy-protected outputs.
Vector confidence intervals are marginal, not simultaneous confidence regions.

## Validation and scope

```powershell
python -m benchmarks.coverage --trials 1000        # --mu sets the privacy level (default 1.0)
python -m benchmarks.coverage_mu_sweep --trials 1000
python -m benchmarks.plot_coverage_mu_sweep        # needs matplotlib
python -m benchmarks.coverage_b_sweep --trials 1000
python -m benchmarks.plot_coverage_b_sweep         # needs matplotlib
python -m benchmarks.coverage_n_sweep --trials 1000
python -m benchmarks.plot_coverage_n_sweep         # needs matplotlib
python -m benchmarks.coverage_validation --trials 1000
python -m benchmarks.plot_coverage_validation      # needs matplotlib
python -m benchmarks.coverage_heldout --jobs 8    # uses the frozen rules in coverage_rules_frozen.json
python -m benchmarks.coverage_penalty_mechanism --trials 1000
python -m benchmarks.plot_coverage_heldout         # needs matplotlib
python -m benchmarks.throughput                    # throughput/scaling/memory; --backends numpy rust
python -m benchmarks.plot_throughput               # needs matplotlib
python -m benchmarks.matched_pipeline
python -m benchmarks.deconvolution_scaling
python -m benchmarks.matched_rust_pipeline --trials 20
python -m benchmarks.accounting_reference
python -m benchmarks.accounting_quadrature
```

R comparison drivers require the pinned source checkout and a local R package;
setup and provenance are in [the first comparison](benchmarks/UPSTREAM_COMPARISON.md).
They currently assume this Windows machine's R path. Core library use does
not require R; fixtures allow tests without R. Benchmark memory measurement
uses the optional development dependency psutil.

Native default inference scaled to 64,000 latent points in .584 s and 225 MB
peak process working set; a single full covariance at that size would occupy
32.77 GB. This uses low-rank output, and does not claim an executed R comparison
at that size or better statistical performance from increasing the grid.

This implements the Gaussian core, not all paper experiments. Remaining work
includes sensitivity-aware logistic/quantile regression adapters, broader
coverage and throughput sweeps, certified accountant arithmetic, and further
Rust optimization beyond the optional mean-sampling backend. Source boundaries:
`bootstrap.py`, `privacy.py`, `accounting.py`, `deconvolution.py`; the earlier
experimental FFT model and Algorithm 2 remain in `inference.py`.

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and
[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) for attribution. Third-party dependencies
retain their respective licenses.

## No warranty or guarantee

This research software is provided **"AS IS", without warranties or guarantees
of any kind**, express or implied, to the extent permitted by applicable law.
We do not guarantee correctness, privacy protection, statistical coverage,
performance, security, or suitability for any particular purpose. Tests and
benchmark results describe specific evaluated conditions and do not establish
such guarantees. You are responsible for validating the software and its
assumptions for your use. See Sections 7 and 8 of the [license](LICENSE) for the
full warranty disclaimer and limitation of liability.
