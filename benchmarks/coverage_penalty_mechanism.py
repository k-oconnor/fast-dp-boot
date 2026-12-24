"""Exploratory mechanism check for the B dependence at fixed noise ratio (Phase 6).

Run from the repository root:
    python -m benchmarks.coverage_penalty_mechanism --trials 1000

Mathematical fact: the reference deconvolution minimises
    -sum_{b=1..B} log p(z_b) + penalty * ||alpha||,   penalty = 0.1 (fixed),
so the penalty's weight relative to the likelihood scales as 0.1/B. A fixed
penalty is therefore relatively stronger at small B. Whether that, rather than
the information in B noisy replicates, drives the larger width inflation at small
B is an empirical question. This script refits the SAME private releases with
  default:  penalty 0.1 (the estimator in every other benchmark)
  scaled:   penalty 0.1 * B / 200 (constant per-replicate weight; equal at B = 200)
  weak:     penalty 1e-4
for clipped normal data, mu = 0.5, B in {50, 100, 200, 400, 800}, r in {1.15, 1.9}.
If "scaled" removes the B dependence, the penalty explains it; B dependence that
survives under "weak" reflects finite-B information.

This is a diagnostic of the estimator, not a proposal to change its defaults, and
it is NOT part of the frozen held-out evaluation. Seed 20261213 (independent of the
held-out seed 20261212). Paper asymptotic calibration, not a privacy guarantee.
"""
import benchmarks.coverage_mu_sweep as mu_sweep  # noqa: I001  (pins threads before NumPy loads)

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import binomtest, norm  # noqa: E402

from dp_boot import asymptotic_calibration, bootstrap_mean, deconvolve  # noqa: E402
from benchmarks.coverage import ALPHA  # noqa: E402
from benchmarks.coverage_validation import DISTRIBUTIONS, datasets, noise_ratio, trial_streams  # noqa: E402

SEED = 20261213
MU = .5
REPLICATES = (50, 100, 200, 400, 800)
TARGETS = (1.15, 1.9)
VARIANTS = {"default": lambda b: .1, "scaled": lambda b: .1*b/200, "weak": lambda b: 1e-4}


def cell(args):
    b, target, trials = args
    spec = DISTRIBUTIONS["clipped_normal"]
    sd = math.sqrt(spec["variance"])
    n = round((1.125*math.sqrt(b)/(target*MU*sd))**2)
    calibration = asymptotic_calibration(1/n, b, MU*np.sqrt(2-2/np.e)/1.125)
    streams = trial_streams("clipped_normal", SEED)
    oracle = 2*norm.ppf(1-ALPHA/2)*sd/math.sqrt(n)
    out = {v: dict(covered=0, widths=[], converged=0) for v in VARIANTS}
    for i, x in enumerate(datasets("clipped_normal", n, trials, SEED)):
        release = bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=calibration, rng=streams(i))
        for v, penalty in VARIANTS.items():
            fit = deconvolve(release, penalty=penalty(b))
            lo, hi = fit.interval(ALPHA)
            out[v]["covered"] += bool(lo <= spec["mean"] <= hi)
            out[v]["widths"].append(hi-lo)
            out[v]["converged"] += fit.converged
    result = dict(replicates=b, target_r=target, n=n, r=noise_ratio(n, b, MU, sd), trials=trials, variants={})
    for v, s in out.items():
        w = np.array(s["widths"])
        ci = binomtest(s["covered"], trials).proportion_ci()
        result["variants"][v] = dict(penalty=VARIANTS[v](b), coverage=s["covered"]/trials,
                                     coverage_95_percent_interval=[float(ci.low), float(ci.high)],
                                     width_over_oracle=float(w.mean()/oracle),
                                     width_over_oracle_se=float(w.std(ddof=1)/math.sqrt(trials)/oracle),
                                     converged=s["converged"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/coverage_penalty_mechanism.json"))
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("--trials must be at least 2")
    tasks = [(b, t, args.trials) for t in TARGETS for b in REPLICATES]
    with ProcessPoolExecutor(args.jobs) as pool:
        cells = list(pool.map(cell, tasks))
    for c in cells:
        print(f"r={c['target_r']} B={c['replicates']:4d} n={c['n']:6d}: " + "  ".join(
            f"{v} f={s['width_over_oracle']:.3f} cov={s['coverage']:.3f}" for v, s in c["variants"].items()))
    result = dict(measured_at_utc=datetime.now(timezone.utc).isoformat(), seed=SEED, mu=MU, trials=args.trials,
                  variants={v: f(200) for v, f in VARIANTS.items()} | {"scaled": "0.1*B/200"},
                  environment=mu_sweep.environment(), cells=cells,
                  notes="Exploratory diagnostic; not part of the frozen held-out evaluation; the library's "
                        "default penalty (0.1) is unchanged.")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
