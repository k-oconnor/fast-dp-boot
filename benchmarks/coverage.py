"""Synthetic bounded-mean utility experiment; not a coverage guarantee."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import binomtest, norm
from dp_boot import bootstrap_mean, asymptotic_calibration, asymptotic_interval, deconvolve, deconvolve_fft

SEED = 20261021
N, REPLICATES, ALPHA = 2000, 200, .1
TRUE_MEAN = .5


def positive_finite(text):
    """argparse type: a finite float strictly greater than zero."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be positive and finite, got {text!r}")
    return value


def replicate_count(text):
    """argparse type: an integer bootstrap replicate count of at least two."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 2:
        raise argparse.ArgumentTypeError(f"must be at least 2, got {text!r}")
    return value


def sample_size(text):
    """argparse type: an integer sample size of at least two."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 2:
        raise argparse.ArgumentTypeError(f"must be at least 2, got {text!r}")
    return value


def iter_legacy_datasets(trials, n=N):
    """Yield the datasets of the original single stream (B=200) at sample size n.

    In run()'s default mode one stream feeds data, resampling and noise, so
    the datasets after trial 1 depend on B. Replaying the B=200 consumption
    yields exactly the datasets that the default mode generates at this n
    (at n=2000: those of every earlier result), independent of mu (noise
    draws consume the same count at any scale). One dataset in memory at a time.
    """
    rng = np.random.default_rng(SEED)
    c = asymptotic_calibration(1/n, REPLICATES, np.sqrt(2-2/np.e)/1.125)
    for _ in range(trials):
        x = np.clip(rng.normal(.5, 1., n), 0, 1)
        bootstrap_mean(x, bounds=(0, 1), replicates=REPLICATES, calibration=c, rng=rng)
        yield x


def legacy_datasets(trials, n=N):
    """All iter_legacy_datasets(trials, n) as one (trials, n) array."""
    return np.array(list(iter_legacy_datasets(trials, n)))


def run(trials=100, model="reference", mu=1., replicates=REPLICATES, datasets=None, n=N,
        trial_rng=None, true_mean=TRUE_MEAN):
    """Return (summary, per-trial records, calibration). main() writes the summary.

    datasets=None: original single seeded stream (reproduces earlier results
    at replicates=200, n=2000). With datasets (an array or iterator of length-n
    rows, e.g. iter_legacy_datasets), trial i uses
    datasets[i] and its own bootstrap/noise stream SeedSequence([SEED, i]),
    so every (B, mu) configuration sees matched data and common seeds.
    trial_rng (matched mode only): callable i -> Generator replacing that
    per-trial stream. true_mean: the population mean coverage is scored against.
    Records also hold a non-private Wald interval mean +/- z*s/sqrt(n) (data only).
    Records add endpoints, data digests and stage timings; timing does not
    touch any random stream, so the summary is unaffected.
    """
    matched = datasets is not None
    if matched and hasattr(datasets, "__len__") and len(datasets) < trials:
        raise ValueError("need one dataset per trial")
    if trial_rng is not None and not matched:
        raise ValueError("trial_rng requires datasets")
    data = iter(datasets) if matched else None
    rng = np.random.default_rng(SEED)
    b, alpha = replicates, ALPHA
    calibration_mu = mu*np.sqrt(2-2/np.e)/1.125 if model == "reference" else mu
    c = asymptotic_calibration(1/n, b, calibration_mu)
    results = {key: [] for key in ["asymptotic", "deconvolution"]}
    records = []
    converged = 0
    for i in range(trials):
        if matched:
            x = np.asarray(next(data), dtype=float)
            rng = trial_rng(i) if trial_rng is not None else np.random.default_rng([SEED, i])
            if x.shape != (n,):
                raise ValueError(f"dataset {i} has shape {x.shape}, expected ({n},)")
        else:
            # Symmetric clipping gives exact population mean .5.
            x = np.clip(rng.normal(.5, 1., n), 0, 1)
        start = perf_counter()
        release = bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=c, rng=rng)
        released = perf_counter()
        fit = deconvolve(release) if model == "reference" else deconvolve_fft(release, grid_size=513, spline_knots=25)
        fitted = perf_counter()
        converged += fit.converged
        asymptotic = asymptotic_interval(release, alpha)
        asymptotic_done = perf_counter()
        deconvolution = fit.interval(alpha)
        deconvolution_interval_seconds = perf_counter() - asymptotic_done
        asymptotic_seconds = asymptotic_done - fitted
        intervals = dict(asymptotic=asymptotic, deconvolution=deconvolution)
        for key, interval in intervals.items():
            results[key].append([bool(interval[0] <= true_mean <= interval[1]), float(np.diff(interval)[0])])
        half = norm.ppf(1-alpha/2)*x.std(ddof=1)/np.sqrt(n)
        records.append(dict(release_seconds=released-start, fit_seconds=fitted-released,
                            asymptotic_seconds=asymptotic_seconds,
                            deconvolution_interval_seconds=deconvolution_interval_seconds,
                            converged=bool(fit.converged), nonprivate=[float(x.mean()-half), float(x.mean()+half)],
                            data_digest=hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=8).hexdigest(),
                            **{key: [float(v) for v in interval] for key, interval in intervals.items()}))
    summary = dict(trials=trials, n=n, replicates=b, mu=mu, nominal_coverage=1-alpha,
                   model=model, noise_multiplier=1.125 if model == "reference" else float(np.sqrt(2-2/np.e)),
                   seed=SEED, deconvolution_converged=converged,
                   privacy="paper asymptotic calibration; not a finite privacy guarantee")
    if matched:
        summary["streams"] = ("matched: original B=200 datasets; bootstrap/noise from SeedSequence([seed, trial])"
                              if trial_rng is None else "matched: caller-supplied datasets and per-trial streams")
    for key, values in results.items():
        a = np.asarray(values)
        coverage = a[:, 0].mean()
        ci = binomtest(int(a[:, 0].sum()), trials).proportion_ci()
        summary[key] = dict(coverage=float(coverage), mean_width=float(a[:, 1].mean()),
                            coverage_95_percent_interval=[float(ci.low), float(ci.high)])
    return summary, records, c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--output", default="benchmarks/matched_coverage.json")
    parser.add_argument("--model", choices=["reference", "legacy"], default="reference")
    parser.add_argument("--mu", type=positive_finite, default=1.,
                        help="target mu-GDP level (default 1.0); noise sd scales as 1/mu")
    parser.add_argument("--replicates", type=replicate_count, default=REPLICATES,
                        help="bootstrap replicates B (default 200); noise is recalibrated, sd ~ sqrt(B)")
    parser.add_argument("--n", type=sample_size, default=N,
                        help="sample size (default 2000); sensitivity 1/n and noise are recalibrated")
    parser.add_argument("--matched-datasets", action="store_true",
                        help="reuse the original B=200 datasets with per-trial streams, so results "
                             "at different --replicates share data (see benchmarks.coverage_b_sweep)")
    args = parser.parse_args()
    datasets = iter_legacy_datasets(args.trials, args.n) if args.matched_datasets else None
    summary, _, _ = run(args.trials, args.model, args.mu, args.replicates, datasets, args.n)
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
