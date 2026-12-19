"""Privacy-level (mu) sweep of the bounded-mean coverage experiment.

Run from the repository root:
    python -m benchmarks.coverage_mu_sweep --trials 1000

Varies only mu; n=2000, B=200, alpha=.1, the reference model, the authors'
1.125 noise multiplier convention and seed 20261021 stay fixed, so every
setting sees the same datasets and the same standard-normal noise draws
(paired comparison, not independent samples). Coverage is empirical for this
synthetic setting only; it is not a finite coverage or privacy guarantee.

Timing: BLAS/OpenMP pools are pinned to one thread before NumPy is imported.
"release" = bootstrap_mean (clipping, resampling, Gaussian noise).
"fit" = deconvolve (reference model fit and pointwise uncertainty; no full
covariance, no interval extraction). Data generation, calibration, interval
construction, startup and I/O are excluded. One untimed warmup on a separate
random stream precedes the timed trials.
"""
import os

THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for _name in THREAD_VARIABLES:
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from importlib.metadata import version  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from dp_boot import asymptotic_calibration, bootstrap_mean, deconvolve  # noqa: E402
from benchmarks.coverage import ALPHA, N, REPLICATES, positive_finite, run  # noqa: E402

DEFAULT_MUS = (.3, 1., 3.)


def environment():
    def sysctl(key):
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    try:
        from threadpoolctl import threadpool_info
        pools = [{k: p.get(k) for k in ("user_api", "internal_api", "version", "num_threads")}
                 for p in threadpool_info()]
    except ImportError:
        pools = "threadpoolctl not installed; pools not verified"
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
                platform=platform.platform(), machine=platform.machine(),
                processor=sysctl("machdep.cpu.brand_string") or platform.processor(),
                # "1" = x86_64 Python translated by Rosetta 2 on Apple silicon (slower timings).
                rosetta_translated=sysctl("sysctl.proc_translated"),
                logical_cpus=os.cpu_count(), memory_bytes=int(sysctl("hw.memsize") or 0) or None,
                numpy=np.__version__, scipy=version("scipy"),
                thread_environment={k: os.environ.get(k) for k in THREAD_VARIABLES},
                thread_pools=pools)


def diagnostics(records, sigma, replicates=REPLICATES):
    """Count numerical failures and boundary behavior from per-trial records."""
    out = {}
    floor = 2*norm.ppf(1-ALPHA/4)*np.sqrt(sigma**2/replicates)  # asymptotic width when signal==0
    for key in ("asymptotic", "deconvolution"):
        e = np.array([r[key] for r in records])
        finite = np.isfinite(e).all(axis=1)
        out[key] = dict(nonfinite_endpoints=int((~finite).sum()),
                        inverted_intervals=int((finite & (e[:, 0] > e[:, 1])).sum()),
                        zero_width_intervals=int((finite & (e[:, 0] == e[:, 1])).sum()))
    widths = np.array([r["asymptotic"][1]-r["asymptotic"][0] for r in records])
    # Algorithm 2 clamps the signal-variance bound at zero; then width hits this floor.
    out["asymptotic"]["signal_variance_clamped_at_zero"] = int(np.isclose(widths, floor, rtol=1e-9, atol=0).sum())
    out["deconvolution"]["not_converged"] = int(sum(not r["converged"] for r in records))
    return out


def timing(records):
    stats = {}
    for stage in ("release_seconds", "fit_seconds"):
        v = np.array([r[stage] for r in records])
        stats[stage] = dict(median=float(np.median(v)), p10=float(np.quantile(v, .1)),
                            p90=float(np.quantile(v, .9)), samples=len(v))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--mu", type=positive_finite, nargs="+", default=list(DEFAULT_MUS))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/coverage_mu_sweep.json"))
    parser.add_argument("--trials-csv", type=Path, default=Path("benchmarks/coverage_mu_sweep_trials.csv"))
    parser.add_argument("--baseline", type=Path, default=Path("benchmarks/matched_coverage.json"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")

    # Untimed warmup on its own stream: imports, allocator, lazy SciPy paths.
    warm = asymptotic_calibration(1/N, REPLICATES, 1.)
    deconvolve(bootstrap_mean(np.random.default_rng(0).random(N), bounds=(0, 1),
                              replicates=REPLICATES, calibration=warm, rng=1))

    baseline = json.loads(args.baseline.read_text()) if args.baseline.exists() else None
    settings, rows = [], []
    for mu in args.mu:
        try:
            summary, records, calibration = run(args.trials, "reference", mu)
        except Exception as error:  # report, keep sweeping
            settings.append(dict(mu=mu, error=f"{type(error).__name__}: {error}"))
            print(f"mu={mu}: FAILED {type(error).__name__}: {error}", flush=True)
            continue
        entry = dict(mu=mu, noise_sd=float(calibration.sigma), summary=summary,
                     covered_counts={k: round(summary[k]["coverage"]*args.trials)
                                     for k in ("asymptotic", "deconvolution")},
                     diagnostics=diagnostics(records, calibration.sigma), timing=timing(records))
        if baseline is not None and mu == baseline.get("mu") and args.trials == baseline.get("trials"):
            entry["matches_checked_in_baseline"] = summary == baseline
        settings.append(entry)
        for i, r in enumerate(records, 1):
            rows.append([mu, i, *r["asymptotic"], *r["deconvolution"], int(r["converged"]),
                         f"{r['release_seconds']:.9f}", f"{r['fit_seconds']:.9f}"])
        print(f"mu={mu}: asymptotic {summary['asymptotic']['coverage']:.3f}, "
              f"deconvolution {summary['deconvolution']['coverage']:.3f}, "
              f"converged {summary['deconvolution_converged']}/{args.trials}", flush=True)

    result = dict(measured_at_utc=datetime.now(timezone.utc).isoformat(), trials=args.trials,
                  fixed=dict(n=N, replicates=REPLICATES, alpha=ALPHA, model="reference",
                             noise_multiplier=1.125, seed=20261021, true_mean=.5),
                  noise_sd_formula="1.125*sqrt(B)/(n*mu)", environment=environment(),
                  settings=settings, timing_scope=__doc__.split("Timing:")[1].strip(),
                  trials_csv=args.trials_csv.as_posix(),
                  notes="Same seed at every mu: paired datasets and noise draws. "
                        "Empirical coverage for one synthetic setting, not a guarantee.")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    with args.trials_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mu", "trial", "asymptotic_lower", "asymptotic_upper", "deconvolution_lower",
                         "deconvolution_upper", "converged", "release_seconds", "fit_seconds"])
        writer.writerows(rows)
    print(f"wrote {args.output} and {args.trials_csv}")


if __name__ == "__main__":
    main()
