# Fixed-noise diagnostic for the replicate-count effect (μ = 0.3, n = 2,000)

**Question.** In the B sweep, intervals widened as B rose. How much of that widening persists
when the per-replicate Gaussian noise SD is held fixed?

## Setup

This experiment reuses the B sweep's setup:
- **Data and target.** Clipped normal data, clip(Normal(0.5, 1), 0, 1), with true mean 0.5,
  n = 2,000 and nominal coverage 90%.
- **Estimator.** The reference `deconvolve()` (grid 1,000, spline degree 5, penalty 0.1), with
  intervals from `.interval(0.1)`.
- **Calibration.** `asymptotic_calibration(1/n, B, μ·√(2−2/e)/1.125)`, giving a per-replicate
  noise SD of 1.125·√B / (n·μ).
- **Random streams.**
  - Datasets come from replaying the original single stream (seed 20261021) at B = 200, the same
    1,000 datasets for every cell.
  - Trial i uses the bootstrap and noise stream `SeedSequence([20261021, i])`.

## How this calibration differs from the fixed-μ B sweep

The [B sweep](B_SWEEP_RESULTS.md) holds the privacy level fixed (μ = 0.3) and recalibrates the
noise for each B. Because the asymptotic calibration composes B releases, the per-replicate noise
SD grows as √B: 0.013 at B = 50, 0.027 at B = 200, 0.059 at B = 1,000. The sample size stays at
n = 2,000 throughout, so the sampling SE of the mean (σₓ/√n = 0.4303/√2000 = 0.00962) does not
change, and the ratio of per-replicate noise SD to sampling SE rises from 1.38 to 2.76 to 6.16.

The fixed-noise condition instead holds the per-replicate SD at its B = 200 value (0.026517,
ratio 2.76) for every B. In code this means passing μ_eff = 0.3·√(B/200) to the same calibration,
so the B = 200 cell is the identical computation. The privacy level therefore differs across B:
μ_eff = 0.15 at B = 50 (more private) and μ_eff = 0.67 at B = 1,000 (less private). That is why it
is a diagnostic rather than an alternative calibration.

The two conditions:
- **Original calibration** uses μ = 0.3 at every B.
- **Fixed noise** uses the B = 200 noise SD (0.026517) at every B. This is diagnostic only: at
  B = 50 and B = 1,000 the privacy guarantee is not matched. Within a trial and B, both conditions
  use the same bootstrap draws and the same standard-normal draws; only the noise scale changes.

## Results

Each cell has 1,000 trials. Coverage intervals are exact binomial (Clopper–Pearson) at 95%.

| Condition | B | Noise SD per replicate | Noise SD / sampling SE | Covered | Coverage | 95% exact CI | Mean width | Fit failures |
|---|---|---|---|---|---|---|---|---|
| Original calibration | 50 | 0.013258 | 1.38 | 950 | 95.0% | [93.46, 96.27] | 0.03965 | 0 |
| Original calibration | 200 | 0.026517 | 2.76 | 993 | 99.3% | [98.56, 99.72] | 0.05273 | 0 |
| Original calibration | 1,000 | 0.059293 | 6.16 | 1000 | 100.0% | [99.63, 100] | 0.08609 | 0 |
| Fixed noise (diagnostic) | 50 | 0.026517 | 2.76 | 997 | 99.7% | [99.13, 99.94] | 0.06579 | 0 |
| Fixed noise (diagnostic) | 200 | 0.026517 | 2.76 | 993 | 99.3% | [98.56, 99.72] | 0.05273 | 0 |
| Fixed noise (diagnostic) | 1,000 | 0.026517 | 2.76 | 973 | 97.3% | [96.10, 98.21] | 0.04325 | 0 |

**Fit failures.** A fit failure is any of: `deconvolve()` did not converge, a non-finite endpoint,
or an inverted interval. Failed trials would stay in the coverage denominator. There were none.

**Change in mean width from B = 50 to B = 1,000:**

| Condition | Change | Relative change |
|---|---|---|
| Original calibration | +0.04644 | +117% |
| Fixed noise | −0.02254 | −34% |

**Paired width difference (fixed minus original, same trials):**

| B | Mean | Median | Fixed wider in | Median ratio (fixed / original) |
|---|---|---|---|---|
| 50 | +0.02615 | +0.02594 | 1,000/1,000 trials | 1.66 |
| 200 | 0 | 0 | — | 1 (identical) |
| 1,000 | −0.04283 | −0.04267 | 0/1,000 trials | 0.50 |

## Checks

- **Same draws, different scale.** At B = 200 the two conditions gave identical endpoints, noise
  SD and coverage indicators in all 1,000 trials. For 25 trials at each B, each release equals
  "bootstrap means + σ × the same standard normals" exactly, at both noise scales.
- **Matches the saved sweep.** The original-calibration cells reproduce `coverage_b_sweep.json`
  exactly (coverage and mean width). All 3,000 per-trial endpoints are identical to the local
  `coverage_b_sweep_trials.csv`, with a maximum difference of 0. That includes the reported 95.0%
  at B = 50 and 100.0% at B = 1,000. There was no mismatch to explain.
- **Fixed noise really is fixed.** The noise SD varies by 3.5e-18 across B.

## Interpretation (diagnostic)

The widening does not persist when the per-replicate noise is fixed: width falls by 34% from
B = 50 to B = 1,000 instead of rising by 117%. Coverage moves toward the target, from 99.7% to
97.3%, but stays above 90%.

In this workload, then, the widening comes with the calibration's √B growth in per-replicate
noise, not with additional replicates by themselves. Under fixed per-replicate noise, the noise in
the average of the B replicates shrinks as 1/√B, so this is a diagnostic of the observed pattern,
not a privacy-matched comparison.

This experiment does not by itself show that the method or the implementation needs a change. It
separates the two factors that move together in the B sweep; a privacy-matched comparison is still
needed before drawing that conclusion.

## Rerun

From the repository root (the script pins BLAS/OpenMP to one thread):

```
python -m benchmarks.coverage_fixed_noise --trials 1000
```

This takes about 47 s on an Apple M4 Pro (native arm64, Python 3.12.2, NumPy 1.26.4) and writes
[coverage_fixed_noise.json](coverage_fixed_noise.json). The script is
[coverage_fixed_noise.py](coverage_fixed_noise.py). The prior sweep files are not modified. The
per-trial CSV check runs only if `coverage_b_sweep_trials.csv` exists, which
`python -m benchmarks.coverage_b_sweep --trials 1000` writes; the JSON check against
`coverage_b_sweep.json` always runs.
