"""Bootstrap replicate-count (B) sweep of the bounded-mean coverage experiment.

Run from the repository root:
    python -m benchmarks.coverage_b_sweep --trials 1000

Grid: B in {50, 100, 200, 500, 1000} x mu in {0.3, 1.0}. Fixed: n=2000,
alpha=.1, reference estimator, seed 20261021. Noise is recalibrated for each
B with the existing convention sigma = 1.125*sqrt(B)/(n*mu) (paper asymptotic
calibration at the authors' rounded multiplier).

Random streams: the original benchmark draws data, resamples and noise from
one stream, so its datasets after trial 1 depend on B. Every grid cell here
uses the original 1,000 datasets (recovered by replaying that stream at B=200)
and, for trial i, its own bootstrap/noise stream SeedSequence([seed, i]),
shared by all (B, mu). Each cell therefore sees identical data and common
seeds. Separately, B=200 is rerun with the original single stream and must
reproduce benchmarks/coverage_mu_sweep.json exactly.

Timing (one BLAS/OpenMP thread, pinned before NumPy loads, as in the mu sweep):
"release" = bootstrap_mean (clipping, resampling, Gaussian noise);
"fit" = deconvolve (fit + pointwise uncertainty; no full covariance);
"asymptotic" = asymptotic_interval. Data generation, calibration,
deconvolution interval extraction, startup and I/O are excluded.
"""
import benchmarks.coverage_mu_sweep as mu_sweep  # noqa: I001  (pins threads before NumPy loads)

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.stats import chi2, norm  # noqa: E402

from dp_boot import asymptotic_calibration, bootstrap_mean, deconvolve  # noqa: E402
from benchmarks.coverage import (ALPHA, N, REPLICATES, SEED, TRUE_MEAN, legacy_datasets,  # noqa: E402
                                 positive_finite, replicate_count, run)

DEFAULT_BS = (50, 100, 200, 500, 1000)
DEFAULT_MUS = (.3, 1.)


def clipped_normal_variance():
    """Population variance of clip(Normal(.5, 1), 0, 1) (mean exactly .5)."""
    second = quad(lambda x: x*x*norm.pdf(x, .5, 1.), 0, 1)[0] + norm.sf(1, .5, 1.)
    return second - TRUE_MEAN**2


def asymptotic_width_plugin(signal_variance, sigma, b):
    """Algorithm 2's width with the replicate variance replaced by its expectation.

    signal_variance: variance of the noiseless bootstrap means (~ Var(x)/n).
    A first-order guide to how width scales with B and sigma, not an exact mean.
    """
    omega = ALPHA/2
    total = signal_variance + sigma**2
    signal = max(0., (b-1)*total/chi2.ppf(ALPHA-omega, b-1) - sigma**2)
    return 2*norm.ppf(1-omega/2)*np.sqrt(signal + (signal+sigma**2)/b)


def timing(records):
    out = {}
    for stage in ("release_seconds", "fit_seconds", "asymptotic_seconds"):
        v = np.array([r[stage] for r in records])
        out[stage] = dict(median=float(np.median(v)), p10=float(np.quantile(v, .1)),
                          p90=float(np.quantile(v, .9)), samples=len(v))
    return out


def analysis(records, sigma, b, signal_variance, true_mean=TRUE_MEAN):
    """Separate center error from width: coverage needs width ~ 2*z*sd(center error)."""
    noise_free = 2*norm.ppf(1-ALPHA/2)*np.sqrt(signal_variance)
    out = dict(noise_sd_over_sampling_sd=float(sigma/np.sqrt(signal_variance)),
               noise_sd_of_replicate_average=float(sigma/np.sqrt(b)),
               noise_free_width=float(noise_free))
    for key in ("asymptotic", "deconvolution"):
        e = np.array([r[key] for r in records])
        center, width = e.mean(axis=1), e[:, 1]-e[:, 0]
        error = center - true_mean
        out[key] = dict(center_error_sd=float(error.std(ddof=1)), center_error_mean=float(error.mean()),
                        # Width a centered normal interval would need to hit 90% given this center error.
                        calibrated_width=float(2*norm.ppf(1-ALPHA/2)*error.std(ddof=1)),
                        width_sd=float(width.std(ddof=1)),
                        width_quantiles=[float(q) for q in np.quantile(width, [.1, .5, .9])],
                        mean_width_over_noise_free=float(width.mean()/noise_free),
                        missed_low=int((e[:, 0] > true_mean).sum()), missed_high=int((e[:, 1] < true_mean).sum()))
    out["asymptotic"]["plugin_width"] = float(asymptotic_width_plugin(signal_variance, sigma, b))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--replicates", type=replicate_count, nargs="+", default=list(DEFAULT_BS))
    parser.add_argument("--mu", type=positive_finite, nargs="+", default=list(DEFAULT_MUS))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/coverage_b_sweep.json"))
    parser.add_argument("--trials-csv", type=Path, default=Path("benchmarks/coverage_b_sweep_trials.csv"))
    parser.add_argument("--mu-sweep", type=Path, default=Path("benchmarks/coverage_mu_sweep.json"),
                        help="prior results that the original-stream B=200 rerun must reproduce")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")

    warm = asymptotic_calibration(1/N, REPLICATES, 1.)
    deconvolve(bootstrap_mean(np.random.default_rng(0).random(N), bounds=(0, 1),
                              replicates=REPLICATES, calibration=warm, rng=1))

    signal_variance = clipped_normal_variance()/N
    datasets = legacy_datasets(args.trials)
    replay_digests = [hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=8).hexdigest()
                      for x in datasets]
    prior = {}
    if args.mu_sweep.exists():
        sweep = json.loads(args.mu_sweep.read_text())
        if sweep.get("trials") == args.trials:
            prior = {s["mu"]: s["summary"] for s in sweep["settings"] if "summary" in s}

    # 1) Original single stream at B=200: must equal the mu sweep exactly.
    reproduction, legacy_records = [], {}
    for mu in args.mu:
        summary, records, _ = run(args.trials, "reference", mu, REPLICATES)
        digests = [r["data_digest"] for r in records]
        legacy_records[mu] = records
        reproduction.append(dict(mu=mu, replicates=REPLICATES, streams="original single stream",
                                 summary=summary,
                                 matches_mu_sweep=(summary == prior[mu]) if mu in prior else None,
                                 datasets_match_replayed=digests == replay_digests))
        print(f"original-stream B=200 mu={mu}: matches mu sweep = {reproduction[-1]['matches_mu_sweep']}",
              flush=True)

    # 2) Matched grid.
    cells, rows = [], []
    for mu in args.mu:
        for b in args.replicates:
            try:
                summary, records, calibration = run(args.trials, "reference", mu, b, datasets)
            except Exception as error:
                cells.append(dict(replicates=b, mu=mu, error=f"{type(error).__name__}: {error}"))
                print(f"B={b} mu={mu}: FAILED {type(error).__name__}: {error}", flush=True)
                continue
            sigma = float(calibration.sigma)
            cell = dict(replicates=b, mu=mu, noise_sd=sigma, summary=summary,
                        covered_counts={k: round(summary[k]["coverage"]*args.trials)
                                        for k in ("asymptotic", "deconvolution")},
                        deconvolution_convergence_rate=summary["deconvolution_converged"]/args.trials,
                        diagnostics=mu_sweep.diagnostics(records, sigma, b),
                        timing=timing(records), analysis=analysis(records, sigma, b, signal_variance),
                        datasets_match_original=[r["data_digest"] for r in records] == replay_digests)
            if b == REPLICATES:
                old = legacy_records[mu]
                same = {k: int(sum((o[k][0] <= TRUE_MEAN <= o[k][1]) == (r[k][0] <= TRUE_MEAN <= r[k][1])
                                   for o, r in zip(old, records))) for k in ("asymptotic", "deconvolution")}
                cell["versus_original_stream"] = dict(
                    same_coverage_outcome_trials=same,
                    coverage_difference={k: summary[k]["coverage"] - next(
                        x["summary"][k]["coverage"] for x in reproduction if x["mu"] == mu)
                        for k in ("asymptotic", "deconvolution")},
                    note="same datasets; different bootstrap/noise draws")
            cells.append(cell)
            for i, r in enumerate(records):
                rows.append([b, mu, i+1, *r["asymptotic"], *r["deconvolution"], int(r["converged"]),
                             f"{r['release_seconds']:.9f}", f"{r['fit_seconds']:.9f}",
                             f"{r['asymptotic_seconds']:.9f}"])
            print(f"B={b:4d} mu={mu}: sd={sigma:.5f} asym {summary['asymptotic']['coverage']:.3f} "
                  f"w={summary['asymptotic']['mean_width']:.4f} | deconv {summary['deconvolution']['coverage']:.3f} "
                  f"w={summary['deconvolution']['mean_width']:.4f} conv {summary['deconvolution_converged']}",
                  flush=True)

    result = dict(measured_at_utc=datetime.now(timezone.utc).isoformat(), trials=args.trials,
                  fixed=dict(n=N, alpha=ALPHA, model="reference", noise_multiplier=1.125, seed=SEED,
                             true_mean=TRUE_MEAN),
                  grid=dict(replicates=args.replicates, mu=args.mu),
                  noise_sd_formula="1.125*sqrt(B)/(n*mu)",
                  sampling_sd_of_mean=float(np.sqrt(signal_variance)),
                  streams=("Grid: original B=200 datasets (replayed) + per-trial bootstrap/noise streams "
                           "SeedSequence([seed, trial]) shared by every (B, mu). Reproduction: original single stream."),
                  environment=mu_sweep.environment(), reproduction=reproduction, cells=cells,
                  timing_scope=__doc__.split("Timing")[1].strip(), trials_csv=args.trials_csv.as_posix(),
                  notes="Empirical coverage for one synthetic setting; not a finite coverage or privacy guarantee.")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    with args.trials_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["replicates", "mu", "trial", "asymptotic_lower", "asymptotic_upper",
                         "deconvolution_lower", "deconvolution_upper", "converged",
                         "release_seconds", "fit_seconds", "asymptotic_seconds"])
        writer.writerows(rows)
    print(f"wrote {args.output} and {args.trials_csv}")


if __name__ == "__main__":
    main()
