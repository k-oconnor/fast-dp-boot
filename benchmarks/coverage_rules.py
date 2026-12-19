"""Develop and freeze coverage/width rules from EXISTING results only (Phase 6).

Run from the repository root, once, before any held-out run:
    python -m benchmarks.coverage_rules --freeze

Development data: every cell of the mu, B and n sweeps and the cross-distribution
validation (coverage_{mu,b,n}_sweep.json, coverage_validation.json), with exact
duplicates removed (the B sweep's matched n=2000 cells are the n sweep's cells).
Rules are fitted on cells with r <= 3; larger r covers ~100% regardless.

Candidate rules (r = 1.125*sqrt(B)/(sqrt(n)*mu*sigma_x)):
  universal:   near nominal iff r <= 1.3 (N_SWEEP_RESULTS.md)
  b_threshold: acceptable iff r <= a * B**k, fitted to the per-B crossings of the
               observed width inflation f through f* (the f giving 92% coverage)
  continuous:  f(r, B) = sqrt(c0 + exp(c1) * (1 + r**2)**c2 * B**(-c3)),
               coverage(r, B) = 2*Phi(z_.95 * k * f(r, B)) - 1
  r_only:      the same width model without B (comparator, not a candidate)

Width inflation f = mean deconvolution width / oracle width 2*z_.95*sigma_x/sqrt(n).
"acceptable" means true coverage <= 92% (at most 2 points conservative).

The frozen file also fixes the held-out design (new seed, untested cells), each
cell's predictions, and the evaluation protocol, so nothing can be tuned after
held-out data exist. Mathematical facts used: r is the noise sd of one release
divided by sigma_x/sqrt(n) (exact under the calibration); the reference
deconvolution rescales the release by the noise sd, so in the Gaussian limit its
fit depends on (r, B) only. All thresholds and exponents are empirical.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

Z = float(norm.ppf(.95))
SOURCES = ("benchmarks/coverage_mu_sweep.json", "benchmarks/coverage_b_sweep.json",
           "benchmarks/coverage_n_sweep.json", "benchmarks/coverage_validation.json")
FROZEN = Path("benchmarks/coverage_rules_frozen.json")
UNIVERSAL = 1.3
TOLERANCE = .92          # "acceptable" = true coverage <= 92%
FIT_MAX_R = 3.
HELDOUT_SEED = 20261212  # new; earlier runs used 20261021 and 20261211
CLIPPED_NORMAL_SD = 0.4302654589282298   # sd of clip(N(.5, 1), 0, 1); see coverage_b_sweep


def noise_ratio(n, b, mu, sd):
    return 1.125*math.sqrt(b)/(math.sqrt(n)*mu*sd)


def development_cells(root=Path(".")):
    """One record per unique existing cell: (distribution, n, B, mu, r, f, coverage, trials)."""
    out, seen = [], set()

    def add(source, dist, sd, summary):
        n, b, mu = summary["n"], summary["replicates"], summary["mu"]
        width = summary["deconvolution"]["mean_width"]
        coverage = summary["deconvolution"]["coverage"]
        key = (dist, n, b, mu, round(width, 12), coverage)
        if key in seen:
            return
        seen.add(key)
        out.append(dict(source=source, distribution=dist, n=n, replicates=b, mu=mu, r=noise_ratio(n, b, mu, sd),
                        f=width/(2*Z*sd/math.sqrt(n)), coverage=coverage, trials=summary["trials"],
                        asymptotic_coverage=summary["asymptotic"]["coverage"]))

    load = lambda name: json.loads((root/name).read_text())  # noqa: E731
    for c in load(SOURCES[0])["settings"]:
        add("mu_sweep", "clipped_normal", CLIPPED_NORMAL_SD, c["summary"])
    for c in load(SOURCES[1])["cells"]:
        add("b_sweep", "clipped_normal", CLIPPED_NORMAL_SD, c["summary"])
    for c in load(SOURCES[2])["cells"]:
        add("n_sweep", "clipped_normal", CLIPPED_NORMAL_SD, c["summary"])
    for c in load(SOURCES[3])["cells"]:
        add("validation", c["distribution"], c["population"]["sd"], c["summary"])
    return out


def width_model(params, r, b):
    c0, c1, c2, c3 = params
    return np.sqrt(np.maximum(c0 + np.exp(c1)*(1+np.square(r))**c2*np.power(b, -c3), 1e-12))


def r_only_model(params, r, b=None):
    c0, c1, c2 = params
    return np.sqrt(np.maximum(c0 + np.exp(c1)*(1+np.square(r))**c2, 1e-12))


def coverage_from_f(f, k):
    return 2*norm.cdf(Z*k*np.asarray(f))-1


def fit(cells):
    use = [c for c in cells if c["r"] <= FIT_MAX_R]
    r = np.array([c["r"] for c in use])
    b = np.array([c["replicates"] for c in use], float)
    f = np.array([c["f"] for c in use])
    cov = np.array([c["coverage"] for c in use])
    cont = least_squares(lambda t: width_model(t, r, b)-f, [1., 0., 1., .5]).x
    ronly = least_squares(lambda t: r_only_model(t, r)-f, [1., -2., 1.]).x
    k = float(least_squares(lambda t: coverage_from_f(f, t[0])-cov, [1.]).x[0])
    f_star = float(norm.ppf((1+TOLERANCE)/2)/(Z*k))
    crossings = []
    for level in np.unique(b):
        order = np.argsort(r[b == level])
        rr, ff = r[b == level][order], f[b == level][order]
        for j in range(len(rr)-1):
            if ff[j] <= f_star < ff[j+1]:
                crossings.append((float(level), float(rr[j]+(f_star-ff[j])*(rr[j+1]-rr[j])/(ff[j+1]-ff[j]))))
                break
    slope, intercept = np.polyfit(np.log([c[0] for c in crossings]), np.log([c[1] for c in crossings]), 1)
    # Leave-one-B-out CV within development data (exploration diagnostic only).
    cv = {"continuous": [], "r_only": []}
    for level in np.unique(b):
        keep = b != level
        t = least_squares(lambda t: width_model(t, r[keep], b[keep])-f[keep], cont).x
        cv["continuous"] += list(width_model(t, r[~keep], b[~keep])-f[~keep])
        t = least_squares(lambda t: r_only_model(t, r[keep])-f[keep], ronly).x
        cv["r_only"] += list(r_only_model(t, r[~keep])-f[~keep])
    rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))  # noqa: E731
    return dict(
        universal=dict(threshold=UNIVERSAL, statement="near nominal iff r <= 1.3"),
        b_threshold=dict(a=float(math.exp(intercept)), k=float(slope), crossings=crossings,
                         statement="acceptable iff r <= a * B**k"),
        continuous=dict(params=[float(v) for v in cont], k=k, f_star=f_star,
                        statement="f = sqrt(c0 + exp(c1)*(1+r^2)^c2 * B^-c3); "
                                  "coverage = 2*Phi(z_.95*k*f) - 1; acceptable iff predicted coverage <= .92"),
        r_only=dict(params=[float(v) for v in ronly], statement="f = sqrt(c0 + exp(c1)*(1+r^2)^c2) (comparator)"),
        development=dict(cells=len(cells), fitted_cells=len(use), fit_max_r=FIT_MAX_R,
                         r_range=[float(r.min()), float(r.max())], b_levels=sorted({int(v) for v in b}),
                         in_sample_f_rmse=dict(continuous=rmse(width_model(cont, r, b)-f),
                                               r_only=rmse(r_only_model(ronly, r)-f)),
                         leave_one_b_out_f_rmse={k_: rmse(v) for k_, v in cv.items()}))


def predictions(rules, r, b):
    cont = rules["continuous"]
    f = float(width_model(cont["params"], r, b))
    cov = float(coverage_from_f(f, cont["k"]))
    f0 = float(r_only_model(rules["r_only"]["params"], r))
    threshold = rules["b_threshold"]["a"]*b**rules["b_threshold"]["k"]
    return dict(f_continuous=f, coverage_continuous=cov, f_r_only=f0,
                coverage_r_only=float(coverage_from_f(f0, cont["k"])), b_threshold=float(threshold),
                universal="acceptable" if r <= UNIVERSAL else "conservative",
                b_threshold_class="acceptable" if r <= threshold else "conservative",
                continuous_class="acceptable" if cov <= TOLERANCE else "conservative")


def heldout_design():
    """Untested combinations chosen to separate the explanations (see module docstring of coverage_heldout)."""
    from benchmarks.coverage_validation import DISTRIBUTIONS
    cells = []

    def add(block, dist, b, mu, target):
        sd = math.sqrt(DISTRIBUTIONS[dist]["variance"])
        n = round((1.125*math.sqrt(b)/(target*mu*sd))**2)
        cells.append(dict(block=block, distribution=dist, replicates=b, mu=mu, target_r=target, n=n,
                          r=noise_ratio(n, b, mu, sd)))
    # Block A: B varies at FIXED mu = 0.5 and matched r (n recalibrated per cell).
    for b in (50, 100, 200, 400, 800):
        for target in (.9, 1.15, 1.5, 1.9, 2.4):
            add("A_fixed_mu", "clipped_normal", b, .5, target)
        for dist in ("bernoulli", "beta"):
            for target in (1.15, 1.5, 1.9):
                add("A_fixed_mu", dist, b, .5, target)
    # Block M: mu varies at FIXED B and matched r (with block A's mu = 0.5 as the middle level).
    for dist in ("clipped_normal", "bernoulli"):
        for b in (100, 400):
            for mu in (.2, 2.):
                for target in (1.15, 1.5, 1.9):
                    add("M_fixed_B", dist, b, mu, target)
    return cells


PROTOCOL = dict(
    seed=HELDOUT_SEED,
    streams="data: SeedSequence(seed, spawn_key=(d, 0, n)); trial i: SeedSequence(seed, spawn_key=(d, 1, i))",
    primary_trials=1000,
    extension="cells whose 1,000-trial 95% Clopper-Pearson interval for deconvolution coverage contains .92 are "
              "extended to 4,000 trials (trials 1001-4000 of the same streams); cells whose final interval still "
              "contains .92 are 'unresolved' and excluded from classification accuracy",
    observed_label="acceptable if final coverage <= .92, conservative otherwise; legacy label as in Phase 5 "
                   "(interval vs .90) is also reported for the universal rule",
    continuous_metrics="f and coverage: bias, MAE, RMSE, max |error|; standardized coverage residual "
                       "(obs - pred)/sqrt(pred(1-pred)/trials): mean, sd, share |z| > 2",
    invariance_tests="block M vs block A at equal (distribution, B, target r): spread of f across mu; "
                     "block A: monotone decrease of f in B at fixed target r",
    domain="rules apply to the reference estimator, alpha = .1, the paper asymptotic calibration "
           "(sigma = 1.125*sqrt(B)/(n*mu)), data on public bounds (0, 1)",
)


def frozen_payload():
    root = Path(".")
    cells = development_cells(root)
    rules = fit(cells)
    design = [dict(c, predictions=predictions(rules, c["r"], c["replicates"])) for c in heldout_design()]
    sources = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in SOURCES}
    body = dict(rules=rules, protocol=PROTOCOL, heldout_design=design, development_sources=sources,
                development_cells=cells)
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(), sha256_of_body=digest, **body)


def load_frozen(path=FROZEN):
    data = json.loads(Path(path).read_text())
    body = {k: data[k] for k in ("rules", "protocol", "heldout_design", "development_sources", "development_cells")}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != data["sha256_of_body"]:
        raise ValueError(f"{path} was modified after freezing")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--freeze", action="store_true", help=f"write {FROZEN} (refuses to overwrite)")
    parser.add_argument("--output", type=Path, default=FROZEN)
    args = parser.parse_args()
    payload = frozen_payload()
    rules = payload["rules"]
    print(json.dumps({k: v for k, v in rules.items()}, indent=2))
    print(f"held-out cells: {len(payload['heldout_design'])}")
    if args.freeze:
        if args.output.exists():
            parser.error(f"{args.output} exists; frozen rules are never overwritten")
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"froze rules to {args.output} (sha256 {payload['sha256_of_body'][:16]}...)")


if __name__ == "__main__":
    main()
