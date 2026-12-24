"""Fixed-noise diagnostic for the replicate-count (B) effect at mu=0.3, n=2,000.

python -m benchmarks.coverage_fixed_noise --trials 1000

Two conditions, B in {50, 200, 1000}, deconvolution ("reference") intervals:

  calibrated   the benchmark's mu=0.3 asymptotic calibration, so the
               per-replicate noise sd is 1.125*sqrt(B)/(n*mu) and grows with sqrt(B).
  fixed_noise  per-replicate noise sd held at the calibrated B=200 value for
               every B. DIAGNOSTIC ONLY: at B != 200 this is not the same
               privacy guarantee (it is weaker for B > 200, stronger for B < 200).

Implementation: benchmarks.coverage.run() is reused unchanged. Its noise sd is
1.125*sqrt(B)/(n*mu), so fixed_noise passes mu_eff = 0.3*sqrt(B/200), which gives
the B=200 noise sd at every B (at B=200, mu_eff is exactly 0.3, so both
conditions make the identical call).

Pairing: every run uses the B sweep's 1,000 datasets (the original stream
replayed at B=200) and, for trial i, the bootstrap/noise stream
SeedSequence([20261021, i]). At a given B the two conditions therefore use
identical resampling draws and noise draws that differ only by a scale factor.
The calibrated cells reproduce coverage_b_sweep.json exactly (checked below).
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # same single-thread setting as the B sweep

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
from pathlib import Path

import csv

import numpy as np

from benchmarks.coverage import ALPHA, N, SEED, TRUE_MEAN, legacy_datasets, run
from dp_boot import asymptotic_calibration, bootstrap_mean
from dp_boot import bootstrap as _bootstrap

RERUN = ("python -m benchmarks.coverage_fixed_noise --trials 1000"
         "   # from the repository root; BLAS/OpenMP threads are pinned to 1 inside the script")
B_SWEEP_TRIALS = Path(__file__).with_name("coverage_b_sweep_trials.csv")
PAIRING_TRIALS = 25

MU = 0.3
REFERENCE_B = 200
REPLICATES = (50, 200, 1000)
OUTPUT = Path(__file__).with_name("coverage_fixed_noise.json")
B_SWEEP = Path(__file__).with_name("coverage_b_sweep.json")


def calibration_for(mu_eff, b):
    """The exact calibration run() builds for the reference model."""
    return asymptotic_calibration(1/N, b, mu_eff*np.sqrt(2-2/np.e)/1.125)


def pairing_check(datasets, b, mus, trials):
    """Confirm each release is (bootstrap means) + sigma * (the same standard normals).

    Replays bootstrap_mean's own steps on the per-trial stream SeedSequence([SEED, i]):
    sampler first, then B standard normals, and compares with bootstrap_mean's output
    for every noise scale. Exact equality means only the scale differs across conditions.
    """
    exact = 0
    for i in range(trials):
        x = np.asarray(datasets[i], dtype=float)
        rng = np.random.default_rng([SEED, i])
        means = _bootstrap._mean_counts(np.clip(x, 0, 1), b, rng, 32 * 1024**2, auto=True)
        z = rng.standard_normal(b)
        ok = True
        for mu_eff in mus:
            c = calibration_for(mu_eff, b)
            est = bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=c,
                                 rng=np.random.default_rng([SEED, i])).estimates
            ok &= bool(np.array_equal(est, means + c.sigma * z))
        exact += ok
    return dict(trials_checked=trials, exactly_equal=exact)


def cell(summary, records, calibration, condition, mu_eff, b):
    d = summary["deconvolution"]
    ends = np.array([r["deconvolution"] for r in records])
    widths = ends[:, 1] - ends[:, 0]
    finite = np.isfinite(ends).all(axis=1)
    failures = dict(not_converged=int(sum(not r["converged"] for r in records)),
                    nonfinite_endpoints=int((~finite).sum()),
                    inverted_intervals=int((finite & (ends[:, 1] < ends[:, 0])).sum()))
    failures["any"] = int(sum((not r["converged"]) or not f or (f and e[1] < e[0])
                              for r, f, e in zip(records, finite, ends)))
    return dict(condition=condition, replicates=b, mu_passed_to_run=mu_eff,
                fit_failures=failures,
                covered_indicators=[bool(e[0] <= TRUE_MEAN <= e[1]) for e in ends],
                noise_sd=calibration.sigma,
                noise_sd_of_replicate_average=calibration.sigma / np.sqrt(b),
                coverage=d["coverage"], coverage_95_percent_interval=d["coverage_95_percent_interval"],
                covered=int(round(d["coverage"] * summary["trials"])),
                mean_width=d["mean_width"], median_width=float(np.median(widths)),
                deconvolution_converged=summary["deconvolution_converged"], trials=summary["trials"],
                endpoints=[r["deconvolution"] for r in records])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--output", type=Path, default=OUTPUT)
    a = p.parse_args()

    datasets = legacy_datasets(a.trials)
    cells = []
    for b in REPLICATES:
        for condition, mu_eff in (("calibrated", MU), ("fixed_noise", MU * np.sqrt(b / REFERENCE_B))):
            summary, records, calibration = run(a.trials, "reference", mu_eff, b, datasets)
            cells.append(cell(summary, records, calibration, condition, float(mu_eff), b))
            c = cells[-1]
            print(f"{condition:11s} B={b:<5d} noise_sd={c['noise_sd']:.5f} coverage={c['coverage']:.3f} "
                  f"CI=[{c['coverage_95_percent_interval'][0]:.3f}, {c['coverage_95_percent_interval'][1]:.3f}] "
                  f"mean_width={c['mean_width']:.4f}", flush=True)

    by = {(c["condition"], c["replicates"]): c for c in cells}
    pairing = {str(b): pairing_check(datasets, b, (MU, MU * np.sqrt(b / REFERENCE_B)), min(PAIRING_TRIALS, a.trials))
               for b in REPLICATES}
    a200, f200 = by[("calibrated", REFERENCE_B)], by[("fixed_noise", REFERENCE_B)]
    checks = dict(
        b200_identical_endpoints=bool(a200["endpoints"] == f200["endpoints"]),
        b200_identical_noise_sd=bool(a200["noise_sd"] == f200["noise_sd"]),
        b200_identical_coverage_indicators=bool(a200["covered_indicators"] == f200["covered_indicators"]),
        same_bootstrap_and_standard_normal_draws=pairing,
        fixed_noise_sd_spread=float(max(c["noise_sd"] for c in cells if c["condition"] == "fixed_noise")
        - min(c["noise_sd"] for c in cells if c["condition"] == "fixed_noise")),
    )
    if a.trials == 1000 and B_SWEEP.exists():
        saved = {c["replicates"]: c["summary"]["deconvolution"]
                 for c in json.loads(B_SWEEP.read_text())["cells"] if c["mu"] == MU}
        checks["calibrated_matches_b_sweep"] = {
            str(b): bool(saved[b]["coverage"] == by[("calibrated", b)]["coverage"]
                     and saved[b]["mean_width"] == by[("calibrated", b)]["mean_width"]) for b in REPLICATES}
    if a.trials == 1000 and B_SWEEP_TRIALS.exists():
        with B_SWEEP_TRIALS.open() as f:
            rows = [r for r in csv.DictReader(f) if float(r["mu"]) == MU]
        per_trial = {}
        for b in REPLICATES:
            saved_ends = np.array([[float(r["deconvolution_lower"]), float(r["deconvolution_upper"])]
                                   for r in sorted((r for r in rows if int(r["replicates"]) == b),
                                                   key=lambda r: int(r["trial"]))])
            ours = np.array(by[("calibrated", b)]["endpoints"])
            per_trial[str(b)] = dict(trials=len(saved_ends),
                                     identical_endpoints=int((saved_ends == ours).all(axis=1).sum()),
                                     max_abs_endpoint_difference=float(np.abs(saved_ends - ours).max()))
        checks["calibrated_matches_b_sweep_trials_csv"] = per_trial
    paired = {}
    for b in REPLICATES:
        cal, fix = by[("calibrated", b)], by[("fixed_noise", b)]
        cw = np.array([e[1] - e[0] for e in cal["endpoints"]])
        fw = np.array([e[1] - e[0] for e in fix["endpoints"]])
        diff = fw - cw
        paired[str(b)] = dict(mean_difference_fixed_minus_calibrated=float(diff.mean()),
                              median_difference=float(np.median(diff)),
                              sd_difference=float(diff.std(ddof=1)),
                              median_ratio_fixed_over_calibrated=float(np.median(fw / cw)),
                              trials_where_fixed_wider=int((diff > 0).sum()))
    width_change = {}
    for condition in ("calibrated", "fixed_noise"):
        w50, w1000 = by[(condition, 50)]["mean_width"], by[(condition, 1000)]["mean_width"]
        width_change[condition] = dict(mean_width_B50=w50, mean_width_B1000=w1000,
                                       change=w1000 - w50, percent_change=100 * (w1000 / w50 - 1))
    print(json.dumps(dict(checks=checks, width_change=width_change, paired=paired), indent=1))

    out = dict(
        description=__doc__,
        fixed=dict(n=N, mu=MU, alpha=ALPHA, nominal_coverage=1 - ALPHA, true_mean=TRUE_MEAN,
                   data="clip(Normal(.5, 1), 0, 1)", bounds=[0, 1], model="reference (deconvolve)",
                   seed=SEED, reference_replicates=REFERENCE_B),
        privacy=("calibrated: paper asymptotic calibration, not a finite guarantee. fixed_noise: diagnostic only; "
                 "privacy differs across B."),
        environment=dict(python=platform.python_version(), machine=platform.machine(), numpy=np.__version__),
        rerun_command=RERUN,
        failure_definition=("a trial counts as a fit failure if deconvolve() did not converge, an endpoint is "
                            "non-finite, or the interval is inverted; failed trials stay in the coverage denominator"),
        checks=checks,
        width_change_B50_to_B1000=width_change,
        paired_width_difference=paired,
        cells=cells,
    )
    a.output.write_text(json.dumps(out, indent=1))
    print("wrote", a.output)


if __name__ == "__main__":
    main()
