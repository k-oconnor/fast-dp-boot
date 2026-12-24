"""Sample-size (n) x replicate-count (B) x privacy-level (mu) coverage sweep.

Run from the repository root:
    python -m benchmarks.coverage_n_sweep --trials 1000

Grid: n in {500, 2000, 10000} x B in {50, 200, 500} x mu in {0.3, 1.0}.
Fixed: alpha=.1, reference estimator, seed 20261021, clip(Normal(.5, 1), 0, 1)
data on public bounds (0, 1). Sensitivity 1/n and the Gaussian noise are
recalibrated per cell with the existing convention:
sigma = 1.125*sqrt(B)/(n*mu) (paper asymptotic calibration, rounded multiplier).

Random streams: for each n, every cell uses the datasets that the original
single-stream benchmark generates at that n (replayed at B=200; at n=2000
these are the datasets of all earlier results). Trial i draws resamples and
noise from SeedSequence([seed, i]), shared by every (n, B, mu), as in the B
sweep. So cells with the same n see identical data; n=2000 cells must
reproduce benchmarks/coverage_b_sweep.json exactly.

Each cell runs in a fresh, sequential worker process so that peak memory is
per cell. Timing (one BLAS/OpenMP thread, pinned before NumPy loads):
"release" = bootstrap_mean (clipping, resampling, Gaussian noise);
"fit" = deconvolve (fit + pointwise uncertainty; no full covariance);
"asymptotic_interval" = asymptotic_interval; "deconvolution_interval" =
fit.interval (CDF grid brackets). Data generation/replay, calibration,
startup and I/O are excluded.
Memory: "peak_rss" = the worker's ru_maxrss after all trials (includes the
Python/NumPy/SciPy baseline and the dataset replay); "baseline_rss" = ru_maxrss
after imports; "traced_peak_per_trial" = tracemalloc peak of one untimed
release + fit + both intervals at the cell's (n, B, mu).
"""
import benchmarks.coverage_mu_sweep as mu_sweep  # noqa: I001  (pins threads before NumPy loads)

import argparse  # noqa: E402
import csv  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tracemalloc  # noqa: E402

import numpy as np  # noqa: E402

from dp_boot import asymptotic_calibration, asymptotic_interval, bootstrap_mean, deconvolve  # noqa: E402
from benchmarks.coverage import (ALPHA, REPLICATES, SEED, iter_legacy_datasets, positive_finite,  # noqa: E402
                                 replicate_count, run, sample_size)
from benchmarks.coverage_b_sweep import analysis, clipped_normal_variance  # noqa: E402

DEFAULT_NS = (500, 2000, 10000)
DEFAULT_BS = (50, 200, 500)
DEFAULT_MUS = (.3, 1.)
STAGES = ("release_seconds", "fit_seconds", "asymptotic_seconds", "deconvolution_interval_seconds")


def max_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak*1024)  # macOS reports bytes, Linux KiB


def calibration_for(n, b, mu):
    return asymptotic_calibration(1/n, b, mu*np.sqrt(2-2/np.e)/1.125)


def worker(n, b, mu, trials):
    baseline_rss = max_rss_bytes()
    # Untimed warmup at this configuration on its own stream.
    warm = calibration_for(n, b, mu)
    x = np.clip(np.random.default_rng(0).normal(.5, 1., n), 0, 1)
    deconvolve(bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=warm, rng=1))

    summary, records, calibration = run(trials, "reference", mu, b, iter_legacy_datasets(trials, n), n)
    peak_rss = max_rss_bytes()

    tracemalloc.start()
    release = bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=warm, rng=2)
    fit = deconvolve(release)
    fit.interval(ALPHA), asymptotic_interval(release, ALPHA)
    traced_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    sigma = float(calibration.sigma)
    stats = {}
    for stage in STAGES:
        v = np.array([r[stage] for r in records])
        stats[stage] = dict(median=float(np.median(v)), p10=float(np.quantile(v, .1)),
                            p90=float(np.quantile(v, .9)))
    digests = [r["data_digest"] for r in records]
    rows = [[n, b, mu, i+1, *r["asymptotic"], *r["deconvolution"], int(r["converged"]),
             *(f"{r[s]:.9f}" for s in STAGES)] for i, r in enumerate(records)]
    return dict(n=n, replicates=b, mu=mu, noise_sd=sigma, sensitivity=1/n, summary=summary,
                covered_counts={k: round(summary[k]["coverage"]*trials) for k in ("asymptotic", "deconvolution")},
                deconvolution_convergence_rate=summary["deconvolution_converged"]/trials,
                diagnostics=mu_sweep.diagnostics(records, sigma, b), timing=stats,
                analysis=analysis(records, sigma, b, clipped_normal_variance()/n),
                memory=dict(baseline_rss_bytes=baseline_rss, peak_rss_bytes=peak_rss,
                            traced_peak_per_trial_bytes=int(traced_peak)),
                datasets_sha256=hashlib.sha256("".join(digests).encode()).hexdigest(), rows=rows)


def run_worker(n, b, mu, trials):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **{k: "1" for k in mu_sweep.THREAD_VARIABLES})
    out = subprocess.run([sys.executable, "-m", "benchmarks.coverage_n_sweep", "--worker",
                          json.dumps(dict(n=n, replicates=b, mu=mu, trials=trials))],
                         capture_output=True, text=True, env=env)
    if out.returncode != 0:
        tail = out.stderr.strip().splitlines()[-1] if out.stderr.strip() else f"exit {out.returncode}"
        return dict(n=n, replicates=b, mu=mu, error=tail)
    return json.loads(out.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--n", type=sample_size, nargs="+", default=list(DEFAULT_NS))
    parser.add_argument("--replicates", type=replicate_count, nargs="+", default=list(DEFAULT_BS))
    parser.add_argument("--mu", type=positive_finite, nargs="+", default=list(DEFAULT_MUS))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/coverage_n_sweep.json"))
    parser.add_argument("--trials-csv", type=Path, default=Path("benchmarks/coverage_n_sweep_trials.csv"))
    parser.add_argument("--b-sweep", type=Path, default=Path("benchmarks/coverage_b_sweep.json"))
    parser.add_argument("--mu-sweep", type=Path, default=Path("benchmarks/coverage_mu_sweep.json"))
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        config = json.loads(args.worker)
        print(json.dumps(worker(config["n"], config["replicates"], config["mu"], config["trials"])))
        return
    if args.trials < 1:
        parser.error("--trials must be positive")

    cells, rows = [], []
    for n in args.n:
        for mu in args.mu:
            for b in args.replicates:
                cell = run_worker(n, b, mu, args.trials)
                if "error" in cell:
                    print(f"n={n} B={b} mu={mu}: FAILED {cell['error']}", flush=True)
                else:
                    rows.extend(cell.pop("rows"))
                    s, m = cell["summary"], cell["memory"]
                    print(f"n={n:5d} B={b:3d} mu={mu}: ratio {cell['analysis']['noise_sd_over_sampling_sd']:.2f} "
                          f"asym {s['asymptotic']['coverage']:.3f} w={s['asymptotic']['mean_width']:.4f} | "
                          f"deconv {s['deconvolution']['coverage']:.3f} w={s['deconvolution']['mean_width']:.4f} "
                          f"conv {s['deconvolution_converged']} | peak {m['peak_rss_bytes']/2**20:.0f} MiB",
                          flush=True)
                cells.append(cell)

    ok = [c for c in cells if "error" not in c]
    checks = dict(datasets_identical_within_n={
        str(n): len({c["datasets_sha256"] for c in ok if c["n"] == n}) == 1 for n in args.n})

    # Compatibility: n=2000 cells versus the B sweep (same datasets and streams).
    if args.b_sweep.exists():
        b_sweep = json.loads(args.b_sweep.read_text())
        if b_sweep.get("trials") == args.trials:
            previous = {(c["replicates"], c["mu"]): c["summary"] for c in b_sweep["cells"] if "summary" in c}
            matches = {f"B={c['replicates']},mu={c['mu']:g}": c["summary"] == previous[(c["replicates"], c["mu"])]
                       for c in ok if c["n"] == 2000 and (c["replicates"], c["mu"]) in previous}
            checks["n2000_matches_b_sweep"] = matches

    # Baseline: original single stream at n=2000, B=200 versus the mu sweep.
    if args.mu_sweep.exists():
        mu_results = json.loads(args.mu_sweep.read_text())
        if mu_results.get("trials") == args.trials:
            prior = {s["mu"]: s["summary"] for s in mu_results["settings"] if "summary" in s}
            original = {}
            for mu in args.mu:
                if mu in prior:
                    summary, records, _ = run(args.trials, "reference", mu, REPLICATES)
                    digest = hashlib.sha256("".join(r["data_digest"] for r in records).encode()).hexdigest()
                    same_data = [c["datasets_sha256"] == digest for c in ok if c["n"] == 2000]
                    original[f"mu={mu:g}"] = dict(matches_mu_sweep=summary == prior[mu],
                                                  n2000_grid_uses_these_datasets=all(same_data) and bool(same_data))
            checks["original_stream_n2000_B200"] = original
    print("checks:", json.dumps(checks), flush=True)

    result = dict(measured_at_utc=datetime.now(timezone.utc).isoformat(), trials=args.trials,
                  fixed=dict(alpha=ALPHA, model="reference", noise_multiplier=1.125, seed=SEED, true_mean=.5,
                             data="clip(Normal(.5, 1), 0, 1)", bounds=[0, 1]),
                  grid=dict(n=args.n, replicates=args.replicates, mu=args.mu),
                  noise_sd_formula="1.125*sqrt(B)/(n*mu)", sensitivity_formula="1/n",
                  population_sd=float(np.sqrt(clipped_normal_variance())),
                  environment=mu_sweep.environment(), checks=checks, cells=cells,
                  scope=__doc__.split("Each cell runs")[1].strip(), trials_csv=args.trials_csv.as_posix(),
                  notes="Empirical coverage for one synthetic setting; not a finite coverage or privacy guarantee.")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    with args.trials_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["n", "replicates", "mu", "trial", "asymptotic_lower", "asymptotic_upper",
                         "deconvolution_lower", "deconvolution_upper", "converged", *STAGES])
        writer.writerows(rows)
    print(f"wrote {args.output} and {args.trials_csv}")


if __name__ == "__main__":
    main()
