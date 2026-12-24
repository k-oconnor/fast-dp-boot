"""Independent validation of the empirical noise-ratio rule from the n sweep.

Run from the repository root:
    python -m benchmarks.coverage_validation --trials 1000

Rule under test (fitted on clip(Normal(.5, 1), 0, 1), seed 20261021, see
N_SWEEP_RESULTS.md): with r = 1.125*sqrt(B) / (sqrt(n) * mu * sigma_x),
deconvolution 90% intervals are near nominal when r <= 1.3 and overcover
when r > 1.3 (observed gap 1.31-1.38).

Distributions on public bounds (0, 1), with known population mean/sd:
clipped normal clip(N(.5, 1), 0, 1); Bernoulli(.4); Beta(2, 5).
Targets r in {0.8, 1.0, 1.2, 1.3, 1.4, 1.6, 2.0}. Two arms per target share
n (and datasets): (B=100, mu=0.5) and (B=400, mu=1.0), since
(1.125*sqrt(B)/mu)^2 is equal for both; n = round((1.125*sqrt(B)/(r*mu*sigma))^2)
and the realized r is recomputed from the rounded n.

Seeds are new and independent of all earlier results: base seed 20261211;
data for (distribution d, sample size n) from SeedSequence(20261211,
spawn_key=(d, 0, n)); trial i's resamples/noise from SeedSequence(20261211,
spawn_key=(d, 1, i)), shared by both arms. Noise is calibrated per cell with
the existing convention: sensitivity 1/n, sigma = 1.125*sqrt(B)/(n*mu).

Non-private references (no privacy noise, data only):
* oracle width = 2*z_.95*sigma_x/sqrt(n), from the known population sd; it
  is the width a centered normal 90% interval for the mean needs, and the
  denominator of all "width / oracle" ratios;
* Wald interval per trial = mean(x) +/- z_.95 * sd(x, ddof=1)/sqrt(n); its
  coverage shows what a standard non-private interval achieves on that data.

Each cell runs in a fresh, sequential worker process (one BLAS/OpenMP thread):
timing and memory scope as in benchmarks.coverage_n_sweep.
"""
import benchmarks.coverage_mu_sweep as mu_sweep  # noqa: I001  (pins threads before NumPy loads)

import argparse  # noqa: E402
import csv  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tracemalloc  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from dp_boot import asymptotic_calibration, asymptotic_interval, bootstrap_mean, deconvolve  # noqa: E402
from benchmarks.coverage import ALPHA, run  # noqa: E402
from benchmarks.coverage_b_sweep import analysis, clipped_normal_variance  # noqa: E402
from benchmarks.coverage_n_sweep import STAGES, max_rss_bytes  # noqa: E402

SEED = 20261211
TARGETS = (.8, 1., 1.2, 1.3, 1.4, 1.6, 2.)
ARMS = ((100, .5), (400, 1.))
THRESHOLD = 1.3


def _distributions():
    a, b = 2., 5.
    return {
        "clipped_normal": dict(index=0, label="clip(N(.5, 1), 0, 1)", mean=.5,
                               variance=clipped_normal_variance(), discrete=False,
                               draw=lambda rng, n: np.clip(rng.normal(.5, 1., n), 0, 1)),
        "bernoulli": dict(index=1, label="Bernoulli(0.4)", mean=.4, variance=.4*.6, discrete=True,
                          draw=lambda rng, n: rng.binomial(1, .4, n).astype(float)),
        "beta": dict(index=2, label="Beta(2, 5)", mean=a/(a+b), variance=a*b/((a+b)**2*(a+b+1)), discrete=False,
                     draw=lambda rng, n: rng.beta(a, b, n)),
    }


DISTRIBUTIONS = _distributions()


def noise_ratio(n, b, mu, sd):
    return 1.125*math.sqrt(b)/(math.sqrt(n)*mu*sd)


def configurations(targets=TARGETS, arms=ARMS, names=tuple(DISTRIBUTIONS)):
    out = []
    for name in names:
        sd = math.sqrt(DISTRIBUTIONS[name]["variance"])
        for target in targets:
            b0, mu0 = arms[0]
            n = round((1.125*math.sqrt(b0)/(target*mu0*sd))**2)
            for b, mu in arms:
                out.append(dict(distribution=name, target_r=target, n=n, replicates=b, mu=mu,
                                r=noise_ratio(n, b, mu, sd)))
    return out


def datasets(name, n, trials, seed=SEED, start=0):
    """Datasets start, ..., start+trials-1 of the (distribution, n) stream."""
    spec = DISTRIBUTIONS[name]
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(spec["index"], 0, n)))
    for _ in range(start):
        spec["draw"](rng, n)
    for _ in range(trials):
        yield spec["draw"](rng, n)


def trial_streams(name, seed=SEED, start=0):
    index = DISTRIBUTIONS[name]["index"]
    return lambda i: np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(index, 1, start+i)))


def predict(r, threshold=THRESHOLD):
    return "near_nominal" if r <= threshold else "overcover"


def classify(summary, target=1-ALPHA):
    low, high = summary["deconvolution"]["coverage_95_percent_interval"]
    if low <= target <= high:
        return "near_nominal"
    return "overcover" if low > target else "undercover"


def worker(name, n, b, mu, trials, seed=SEED, start=0):
    spec = DISTRIBUTIONS[name]
    baseline_rss = max_rss_bytes()
    calibration = asymptotic_calibration(1/n, b, mu*np.sqrt(2-2/np.e)/1.125)
    x = spec["draw"](np.random.default_rng(0), n)
    deconvolve(bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=calibration, rng=1))

    summary, records, calibration = run(trials, "reference", mu, b, datasets(name, n, trials, seed, start), n,
                                        trial_rng=trial_streams(name, seed, start), true_mean=spec["mean"])
    peak_rss = max_rss_bytes()

    tracemalloc.start()
    release = bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=calibration, rng=2)
    fit = deconvolve(release)
    fit.interval(ALPHA), asymptotic_interval(release, ALPHA)
    traced_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    sd = math.sqrt(spec["variance"])
    summary.update(seed=seed, distribution=name, true_mean=spec["mean"])
    if start:
        summary["first_trial"] = start+1
    wald = np.array([r["nonprivate"] for r in records])
    covered = int(((wald[:, 0] <= spec["mean"]) & (spec["mean"] <= wald[:, 1])).sum())
    from scipy.stats import binomtest
    ci = binomtest(covered, trials).proportion_ci()
    stats = {stage: dict(median=float(np.median([r[stage] for r in records])),
                         p10=float(np.quantile([r[stage] for r in records], .1)),
                         p90=float(np.quantile([r[stage] for r in records], .9))) for stage in STAGES}
    sigma = float(calibration.sigma)
    rows = [[name, n, b, mu, start+i+1, *r["asymptotic"], *r["deconvolution"], *r["nonprivate"], int(r["converged"]),
             *(f"{r[s]:.9f}" for s in STAGES)] for i, r in enumerate(records)]
    return dict(distribution=name, n=n, replicates=b, mu=mu, r=noise_ratio(n, b, mu, sd), noise_sd=sigma,
                population=dict(mean=spec["mean"], sd=sd, discrete=spec["discrete"]),
                oracle_width=float(2*norm.ppf(1-ALPHA/2)*sd/math.sqrt(n)), summary=summary,
                covered_counts={k: round(summary[k]["coverage"]*trials) for k in ("asymptotic", "deconvolution")},
                nonprivate_wald=dict(covered=covered, coverage=covered/trials,
                                     coverage_95_percent_interval=[float(ci.low), float(ci.high)],
                                     mean_width=float((wald[:, 1]-wald[:, 0]).mean())),
                deconvolution_convergence_rate=summary["deconvolution_converged"]/trials,
                diagnostics=mu_sweep.diagnostics(records, sigma, b), timing=stats,
                analysis=analysis(records, sigma, b, spec["variance"]/n, true_mean=spec["mean"]),
                memory=dict(baseline_rss_bytes=baseline_rss, peak_rss_bytes=peak_rss,
                            traced_peak_per_trial_bytes=int(traced_peak)), rows=rows)


def run_worker(config, trials, seed=SEED, start=0):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **{k: "1" for k in mu_sweep.THREAD_VARIABLES})
    payload = json.dumps(dict(distribution=config["distribution"], n=config["n"], replicates=config["replicates"],
                              mu=config["mu"], trials=trials, seed=seed, start=start))
    out = subprocess.run([sys.executable, "-m", "benchmarks.coverage_validation", "--worker", payload],
                         capture_output=True, text=True, env=env)
    if out.returncode != 0:
        tail = out.stderr.strip().splitlines()[-1] if out.stderr.strip() else f"exit {out.returncode}"
        return dict(config, error=tail)
    return dict(json.loads(out.stdout), **{k: config[k] for k in config if k not in ("n", "replicates", "mu",
                                                                                     "distribution", "r")})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--distributions", nargs="+", choices=list(DISTRIBUTIONS), default=list(DISTRIBUTIONS))
    parser.add_argument("--targets", type=float, nargs="+", default=list(TARGETS))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/coverage_validation.json"))
    parser.add_argument("--trials-csv", type=Path, default=Path("benchmarks/coverage_validation_trials.csv"))
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        c = json.loads(args.worker)
        print(json.dumps(worker(c["distribution"], c["n"], c["replicates"], c["mu"], c["trials"],
                                c.get("seed", SEED), c.get("start", 0))))
        return
    if args.trials < 1:
        parser.error("--trials must be positive")

    cells, rows = [], []
    for config in configurations(args.targets, ARMS, args.distributions):
        cell = run_worker(config, args.trials)
        if "error" in cell:
            print(f"{config}: FAILED {cell['error']}", flush=True)
            cells.append(cell)
            continue
        rows.extend(cell.pop("rows"))
        cell["prediction"] = predict(cell["r"])
        cell["observed"] = classify(cell["summary"])
        cell["rule_correct"] = cell["prediction"] == cell["observed"]
        s = cell["summary"]
        print(f"{cell['distribution']:14s} r={cell['r']:.2f} n={cell['n']:6d} B={cell['replicates']} mu={cell['mu']}: "
              f"deconv {s['deconvolution']['coverage']:.3f} ({cell['observed']}, predicted {cell['prediction']}) "
              f"w/oracle {cell['analysis']['deconvolution']['mean_width_over_noise_free']:.2f} | "
              f"asym {s['asymptotic']['coverage']:.3f} | wald {cell['nonprivate_wald']['coverage']:.3f} | "
              f"conv {s['deconvolution_converged']} | peak {cell['memory']['peak_rss_bytes']/2**20:.0f} MiB", flush=True)
        cells.append(cell)

    ok = [c for c in cells if "error" not in c]
    confusion = {}
    for c in ok:
        key = f"predicted_{c['prediction']}"
        confusion.setdefault(key, {}).setdefault(c["observed"], 0)
        confusion[key][c["observed"]] += 1
    result = dict(measured_at_utc=datetime.now(timezone.utc).isoformat(), trials=args.trials, seed=SEED,
                  rule=dict(threshold=THRESHOLD, statement="near nominal if r <= 1.3, overcover if r > 1.3",
                            r_formula="1.125*sqrt(B)/(sqrt(n)*mu*sigma_x)",
                            observed_class="95% Clopper-Pearson interval contains .90 -> near_nominal; "
                                           "lower bound > .90 -> overcover; upper bound < .90 -> undercover"),
                  arms=[dict(replicates=b, mu=mu) for b, mu in ARMS], targets=args.targets,
                  distributions={k: dict(label=v["label"], mean=v["mean"], variance=v["variance"],
                                         sd=math.sqrt(v["variance"]), discrete=v["discrete"])
                                 for k, v in DISTRIBUTIONS.items() if k in args.distributions},
                  reference_intervals=__doc__.split("Non-private references")[1].split("Each cell")[0].strip(),
                  environment=mu_sweep.environment(), confusion=confusion,
                  rule_accuracy=dict(correct=sum(c["rule_correct"] for c in ok), cells=len(ok)),
                  exceptions=[{k: c[k] for k in ("distribution", "n", "replicates", "mu", "r", "prediction",
                                                  "observed")} | {"coverage": c["summary"]["deconvolution"]["coverage"]}
                              for c in ok if not c["rule_correct"]],
                  cells=cells, trials_csv=args.trials_csv.as_posix(),
                  notes="Empirical validation on synthetic data; not a coverage or privacy guarantee.")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    with args.trials_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["distribution", "n", "replicates", "mu", "trial", "asymptotic_lower", "asymptotic_upper",
                         "deconvolution_lower", "deconvolution_upper", "wald_lower", "wald_upper", "converged",
                         *STAGES])
        writer.writerows(rows)
    print("confusion:", json.dumps(confusion))
    print(f"rule correct in {result['rule_accuracy']['correct']}/{result['rule_accuracy']['cells']} cells")
    print(f"wrote {args.output} and {args.trials_csv}")


if __name__ == "__main__":
    main()
