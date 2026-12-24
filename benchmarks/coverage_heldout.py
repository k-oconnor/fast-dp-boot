"""Held-out validation of the frozen coverage/width rules (Phase 6).

Run from the repository root AFTER `python -m benchmarks.coverage_rules --freeze`:
    python -m benchmarks.coverage_heldout --jobs 8

Everything that defines the test - the rules, the cells, each cell's predictions,
the seed and the extension rule - is read from benchmarks/coverage_rules_frozen.json,
whose hash is verified first. Nothing here is fitted.

Design (see coverage_rules.heldout_design):
  Block A_fixed_mu: B in {50, 100, 200, 400, 800} at fixed mu = 0.5, matched target r
    (clipped normal at r in {.9, 1.15, 1.5, 1.9, 2.4}; Bernoulli(.4) and Beta(2, 5) at
    r in {1.15, 1.5, 1.9}). If only r mattered, f would not change with B along a row.
  Block M_fixed_B: mu in {0.2, 2.0} at fixed B in {100, 400} and the same target r
    (clipped normal, Bernoulli); with block A's mu = 0.5 this gives three mu levels.
    If mu mattered beyond r, f would change with mu at fixed (B, r).
  n = round((1.125*sqrt(B)/(r*mu*sigma_x))^2); noise recalibrated per cell
  (sensitivity 1/n, sigma = 1.125*sqrt(B)/(n*mu), the paper asymptotic calibration).

Stage 1 runs 1,000 trials per cell. Stage 2 (pre-registered) extends every cell whose
95% Clopper-Pearson interval for deconvolution coverage contains .92 to 4,000 trials
with trials 1001-4000 of the same streams. Metrics are recomputed from trial rows.

Cells run in parallel worker processes (one BLAS thread each). Their stage timings
are recorded but are NOT throughput measurements; see benchmarks/throughput.py.
"""
import benchmarks.coverage_mu_sweep as mu_sweep  # noqa: I001  (pins threads before NumPy loads)

import argparse  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
import csv  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import binomtest, norm, spearmanr  # noqa: E402

from benchmarks.coverage_rules import FROZEN, TOLERANCE, UNIVERSAL, load_frozen  # noqa: E402
from benchmarks.coverage_validation import DISTRIBUTIONS, run_worker  # noqa: E402
from benchmarks.coverage_n_sweep import STAGES  # noqa: E402

Z = float(norm.ppf(.95))
COLUMNS = ["distribution", "n", "replicates", "mu", "trial", "asymptotic_lower", "asymptotic_upper",
           "deconvolution_lower", "deconvolution_upper", "wald_lower", "wald_upper", "converged", *STAGES]
EXTENDED_TRIALS = 4000


def cp(k, t):
    ci = binomtest(int(k), int(t)).proportion_ci()
    return [float(ci.low), float(ci.high)]


def summarize(cell, rows):
    """Coverage, widths and convergence from trial rows (any number of stages)."""
    a = np.array([[float(v) for v in row[5:12]] for row in rows])
    mean = DISTRIBUTIONS[cell["distribution"]]["mean"]
    sd = math.sqrt(DISTRIBUTIONS[cell["distribution"]]["variance"])
    oracle = 2*Z*sd/math.sqrt(cell["n"])
    t = len(rows)
    out = dict(trials=t, oracle_width=oracle)
    for name, lo, hi in (("deconvolution", 2, 3), ("asymptotic", 0, 1), ("wald", 4, 5)):
        covered = int(((a[:, lo] <= mean) & (mean <= a[:, hi])).sum())
        width = a[:, hi]-a[:, lo]
        out[name] = dict(covered=covered, coverage=covered/t, coverage_95_percent_interval=cp(covered, t),
                         mean_width=float(width.mean()), width_over_oracle=float(width.mean()/oracle),
                         width_over_oracle_se=float(width.std(ddof=1)/math.sqrt(t)/oracle))
    out["converged"] = int(a[:, 6].sum())
    out["nonfinite_or_inverted"] = int((~np.isfinite(a[:, :6]).all(axis=1) | (a[:, 3] < a[:, 2])).sum())
    return out


def errors(pred, obs):
    e = np.asarray(pred)-np.asarray(obs)
    return dict(bias=float(e.mean()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt(np.mean(e*e))),
                max_abs=float(np.abs(e).max()), cells=len(e))


def evaluate(cells):
    final = [c["final"] for c in cells]
    f = np.array([s["deconvolution"]["width_over_oracle"] for s in final])
    cov = np.array([s["deconvolution"]["coverage"] for s in final])
    trials = np.array([s["trials"] for s in final])
    out = dict(continuous={}, classification={}, legacy_universal={})
    for model in ("continuous", "r_only"):
        pf = np.array([c["predictions"][f"f_{model}"] for c in cells])
        pc = np.array([c["predictions"][f"coverage_{model}"] for c in cells])
        z = (cov-pc)/np.sqrt(pc*(1-pc)/trials)
        out["continuous"][model] = dict(
            f=errors(pf, f), coverage=errors(pc, cov),
            standardized_coverage_residual=dict(mean=float(z.mean()), sd=float(z.std(ddof=1)),
                                                share_abs_gt_2=float(np.mean(np.abs(z) > 2))),
            by_block={blk: dict(f=errors(pf[m], f[m]), coverage=errors(pc[m], cov[m]))
                      for blk in sorted({c["block"] for c in cells})
                      for m in [np.array([c["block"] == blk for c in cells])]},
            by_distribution={d: dict(f=errors(pf[m], f[m]), coverage=errors(pc[m], cov[m]))
                             for d in DISTRIBUTIONS
                             for m in [np.array([c["distribution"] == d for c in cells])] if m.any()})
    resolved = [c for c in cells if c["observed_label"] != "unresolved"]
    for rule, key in (("universal", "universal"), ("b_threshold", "b_threshold_class"),
                      ("continuous", "continuous_class")):
        matrix = {}
        for c in resolved:
            p = c["predictions"][key]
            matrix.setdefault(f"predicted_{p}", {}).setdefault(c["observed_label"], 0)
            matrix[f"predicted_{p}"][c["observed_label"]] += 1
        correct = sum(c["predictions"][key] == c["observed_label"] for c in resolved)
        accepted = [c["final"]["deconvolution"]["coverage"] for c in resolved if c["predictions"][key] == "acceptable"]
        rejected_ok = [c for c in resolved if c["predictions"][key] == "conservative"
                       and c["observed_label"] == "acceptable"]
        out["classification"][rule] = dict(
            correct=correct, resolved_cells=len(resolved), confusion=matrix,
            accepted_cells=len(accepted),
            accepted_coverage=dict(mean=float(np.mean(accepted)), max=float(np.max(accepted)),
                                   min=float(np.min(accepted))) if accepted else None,
            false_accept=sum(c["predictions"][key] == "acceptable" and c["observed_label"] == "conservative"
                             for c in resolved),
            false_reject=len(rejected_ok),
            disputed_cells_correct=sum(c["predictions"][key] == c["observed_label"] for c in resolved
                                       if len({c["predictions"][k] for k in ("universal", "b_threshold_class",
                                                                             "continuous_class")}) > 1),
            disputed_cells=sum(len({c["predictions"][k] for k in ("universal", "b_threshold_class",
                                                                  "continuous_class")}) > 1 for c in resolved))
    legacy = {}
    for c in cells:
        low, high = c["final"]["deconvolution"]["coverage_95_percent_interval"]
        observed = "near_nominal" if low <= .9 <= high else ("overcover" if low > .9 else "undercover")
        predicted = "near_nominal" if c["r"] <= UNIVERSAL else "overcover"
        legacy.setdefault(f"predicted_{predicted}", {}).setdefault(observed, 0)
        legacy[f"predicted_{predicted}"][observed] += 1
        c["legacy_observed"] = observed
    out["legacy_universal"] = dict(confusion=legacy, correct=sum(
        ("near_nominal" if c["r"] <= UNIVERSAL else "overcover") == c["legacy_observed"] for c in cells),
        cells=len(cells))
    out["undercover_cells"] = [dict(cell_key(c), coverage=c["final"]["deconvolution"]["coverage"],
                                    interval=c["final"]["deconvolution"]["coverage_95_percent_interval"])
                               for c in cells if c["legacy_observed"] == "undercover"]
    out["unresolved_cells"] = [dict(cell_key(c), coverage=c["final"]["deconvolution"]["coverage"],
                                    interval=c["final"]["deconvolution"]["coverage_95_percent_interval"])
                               for c in cells if c["observed_label"] == "unresolved"]
    # Invariance tests (pre-registered).
    groups = {}
    for c in cells:
        if c["distribution"] in ("clipped_normal", "bernoulli") and c["replicates"] in (100, 400) \
                and c["target_r"] in (1.15, 1.5, 1.9):
            groups.setdefault((c["distribution"], c["replicates"], c["target_r"]), []).append(c)
    mu_test = []
    for (d, b, t), members in sorted(groups.items()):
        if len(members) < 2:
            continue
        fs = {m["mu"]: m["final"]["deconvolution"]["width_over_oracle"] for m in members}
        ses = {m["mu"]: m["final"]["deconvolution"]["width_over_oracle_se"] for m in members}
        covs = {m["mu"]: m["final"]["deconvolution"]["coverage"] for m in members}
        ns = {m["mu"]: m["n"] for m in members}
        mu_test.append(dict(distribution=d, replicates=b, target_r=t, f_by_mu=fs, f_se_by_mu=ses,
                            coverage_by_mu=covs, n_by_mu=ns, f_spread=max(fs.values())-min(fs.values())))
    b_test = []
    for d in DISTRIBUTIONS:
        for t in sorted({c["target_r"] for c in cells if c["block"] == "A_fixed_mu" and c["distribution"] == d}):
            row = sorted((c for c in cells if c["block"] == "A_fixed_mu" and c["distribution"] == d
                          and c["target_r"] == t), key=lambda c: c["replicates"])
            fs = [c["final"]["deconvolution"]["width_over_oracle"] for c in row]
            b_test.append(dict(distribution=d, target_r=t, replicates=[c["replicates"] for c in row], f=fs,
                               coverage=[c["final"]["deconvolution"]["coverage"] for c in row],
                               monotone_decreasing=bool(all(x > y for x, y in zip(fs, fs[1:]))),
                               spearman=float(spearmanr([c["replicates"] for c in row], fs)[0])))
    out["mu_invariance"] = mu_test
    out["b_dependence"] = b_test
    return out


def cell_key(c):
    return {k: c[k] for k in ("block", "distribution", "n", "replicates", "mu", "r")}


def run_stage(configs, trials, seed, jobs, start=0):
    results = [None]*len(configs)

    def one(i):
        t0 = time.perf_counter()
        results[i] = run_worker(configs[i], trials, seed=seed, start=start)
        results[i]["worker_wall_seconds"] = time.perf_counter()-t0
        c = results[i]
        if "error" in c:
            print(f"FAILED {cell_key(configs[i])}: {c['error']}", flush=True)
        else:
            s = c["summary"]["deconvolution"]
            print(f"{c['distribution']:14s} B={c['replicates']:4d} mu={c['mu']:<4} r={c['r']:.3f} n={c['n']:7d} "
                  f"trials {start+1}-{start+trials}: deconv {s['coverage']:.3f} "
                  f"({c['worker_wall_seconds']:.0f} s)", flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, range(len(configs))))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=8, help="parallel worker processes (1 BLAS thread each)")
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/coverage_heldout.json"))
    parser.add_argument("--trials-csv", type=Path, default=Path("benchmarks/coverage_heldout_trials.csv"))
    parser.add_argument("--limit", type=int, help="run only the first N design cells (smoke tests)")
    parser.add_argument("--trials", type=int, help="override the frozen primary trial count (smoke tests)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    frozen = load_frozen(args.frozen)
    protocol = frozen["protocol"]
    seed, primary = protocol["seed"], args.trials or protocol["primary_trials"]
    design = frozen["heldout_design"][:args.limit]
    started = time.perf_counter()

    minimal = lambda c: {k: c[k] for k in ("block", "distribution", "n", "replicates", "mu", "r", "target_r")}  # noqa: E731
    stage1 = run_stage([minimal(c) for c in design], primary, seed, args.jobs)
    failed = [c for c in stage1 if "error" in c]
    if failed:
        raise SystemExit(f"{len(failed)} cells failed; nothing written")
    cells, rows = [], []
    for config, result in zip(design, stage1):
        rows.append(result.pop("rows"))
        cells.append(dict(config, stage1=result, index=len(cells)))
    for c in cells:
        c["final"] = summarize(c, rows[c["index"]])
    extend = [c for c in cells if (lambda lo, hi: lo <= TOLERANCE <= hi)(
        *c["final"]["deconvolution"]["coverage_95_percent_interval"])]
    print(f"stage 2: extending {len(extend)} cells to {EXTENDED_TRIALS} trials", flush=True)
    extra = max(EXTENDED_TRIALS-primary, 0)
    stage2 = run_stage([minimal(c) for c in extend], extra, seed, args.jobs, start=primary) if extend and extra else []
    if any("error" in c for c in stage2):
        raise SystemExit("stage 2 failed; nothing written")
    for c, result in zip(extend, stage2):
        rows[c["index"]].extend(result.pop("rows"))
        c["stage2"] = result
        c["final"] = summarize(c, rows[c["index"]])
    for c in cells:
        low, high = c["final"]["deconvolution"]["coverage_95_percent_interval"]
        c["extended"] = "stage2" in c
        c["observed_label"] = "unresolved" if low <= TOLERANCE <= high and c["extended"] else (
            "acceptable" if c["final"]["deconvolution"]["coverage"] <= TOLERANCE else "conservative")
    evaluation = evaluate(cells)
    result = dict(measured_at_utc=datetime.now(timezone.utc).isoformat(),
                  frozen_rules=dict(path=args.frozen.as_posix(), sha256_of_body=frozen["sha256_of_body"],
                                    frozen_at_utc=frozen["frozen_at_utc"]),
                  protocol=protocol, primary_trials=primary, extended_trials=EXTENDED_TRIALS,
                  jobs=args.jobs, wall_seconds=time.perf_counter()-started,
                  total_trials=sum(c["final"]["trials"] for c in cells),
                  environment=mu_sweep.environment(), rules=frozen["rules"], evaluation=evaluation,
                  cells=cells, trials_csv=args.trials_csv.as_posix(),
                  notes="Empirical held-out validation on synthetic data under the paper's asymptotic "
                        "calibration; not a coverage or privacy guarantee. Stage timings come from parallel "
                        "workers and are not throughput measurements.")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    with args.trials_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for block in rows:
            writer.writerows(block)
    e = evaluation
    for rule, v in e["classification"].items():
        print(f"{rule:12s} correct {v['correct']}/{v['resolved_cells']} (disputed {v['disputed_cells_correct']}/"
              f"{v['disputed_cells']}), false accept {v['false_accept']}, false reject {v['false_reject']}")
    for model, v in e["continuous"].items():
        print(f"{model:12s} f RMSE {v['f']['rmse']:.4f}  coverage RMSE {100*v['coverage']['rmse']:.2f} pt  "
              f"z sd {v['standardized_coverage_residual']['sd']:.2f}")
    print(f"wrote {args.output} and {args.trials_csv} ({result['total_trials']} trials, {result['wall_seconds']:.0f} s)")


if __name__ == "__main__":
    main()
