"""Plot the frozen-rule development data, held-out validation and penalty mechanism.

Run from the repository root after benchmarks.coverage_heldout and
benchmarks.coverage_penalty_mechanism (requires matplotlib):
    python -m benchmarks.plot_coverage_heldout
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

from benchmarks.coverage_rules import TOLERANCE, UNIVERSAL, coverage_from_f, r_only_model, width_model  # noqa: E402
from benchmarks.plot_coverage_mu_sweep import AXIS, GRID, INK, INK_2  # noqa: E402

# Ordinal blue ramp (reference palette steps 300 -> 700), indexed by log B over [50, 1000].
RAMP = LinearSegmentedColormap.from_list("b", ["#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
MARKERS = {50: "o", 100: "s", 200: "^", 400: "D", 500: "P", 800: "v", 1000: "X"}
DIST_LABEL = {"clipped_normal": "clipped normal", "bernoulli": "Bernoulli(0.4)", "beta": "Beta(2, 5)"}


def b_color(b):
    return RAMP((np.log(b)-np.log(50))/(np.log(1000)-np.log(50)))


def tidy(ax):
    ax.grid(color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0)


def inflation_figure(frozen, held, folder):
    rules = frozen["rules"]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    grid = np.linspace(.15, 3, 200)
    for b in (50, 100, 200, 400, 800):
        ax.plot(grid, width_model(rules["continuous"]["params"], grid, b), color=b_color(b), linewidth=1.5, alpha=.9)
        curve = width_model(rules["continuous"]["params"], grid, b)
        inside = curve <= 2.03
        ax.text(grid[inside][-1]+.03, curve[inside][-1], f"B={b}", fontsize=8.5, color=INK, va="center")
    ax.plot(grid, r_only_model(rules["r_only"]["params"], grid), color=INK_2, linewidth=1.2, linestyle="--")
    ax.text(3.03, float(r_only_model(rules["r_only"]["params"], 3.)), "r-only", fontsize=8.5,
            color=INK_2, va="center")
    for c in frozen["development_cells"]:
        if c["r"] <= 3:
            ax.plot(c["r"], c["f"], marker=MARKERS[c["replicates"]], color=b_color(c["replicates"]),
                    markerfacecolor="white", markersize=6, linestyle="none", markeredgewidth=1.2)
    for c in held["cells"]:
        f = c["final"]["deconvolution"]["width_over_oracle"]
        ax.plot(c["r"], f, marker=MARKERS[c["replicates"]], color=b_color(c["replicates"]), markersize=6.5,
                linestyle="none", markeredgecolor="white", markeredgewidth=.8)
    ax.axhline(rules["continuous"]["f_star"], color=INK_2, linewidth=1, linestyle=":")
    ax.text(.17, rules["continuous"]["f_star"]+.012, f"f* = {rules['continuous']['f_star']:.3f} (≈ 92% coverage)",
            fontsize=8.5, color=INK_2)
    ax.set_xlim(.1, 3.35)
    ax.set_ylim(.85, 2.05)
    ax.set_xlabel("Noise ratio r = 1.125·√B / (√n · μ · σₓ)")
    ax.set_ylabel("Width inflation f = mean deconvolution width ÷ oracle width")
    handles = [Line2D([], [], color=b_color(b), marker=MARKERS[b], linestyle="none", label=f"B={b}")
               for b in sorted(MARKERS)]
    handles += [Line2D([], [], color=INK_2, marker="o", markerfacecolor="white", linestyle="none",
                       label="development (fitted)"),
                Line2D([], [], color=INK_2, marker="o", linestyle="none", label="held-out (not fitted)"),
                Line2D([], [], color=INK_2, linewidth=1.5, label="frozen f(r, B) model")]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    tidy(ax)
    n_dev = sum(c["r"] <= 3 for c in frozen["development_cells"])
    fig.suptitle("Width inflation depends on both r and B", x=.01, ha="left", fontsize=12)
    fig.text(.01, .925, f"{n_dev} development cells (r ≤ 3) and {len(held['cells'])} held-out cells; "
                        "curves were frozen before the held-out runs", fontsize=8.5, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(folder/"heldout_inflation.png", dpi=200)
    plt.close(fig)


def prediction_figure(held, folder):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    cells = held["cells"]
    obs_f = np.array([c["final"]["deconvolution"]["width_over_oracle"] for c in cells])
    obs_c = np.array([c["final"]["deconvolution"]["coverage"] for c in cells])
    ci = np.array([c["final"]["deconvolution"]["coverage_95_percent_interval"] for c in cells])
    ev = held["evaluation"]["continuous"]
    for ax, model, title in ((axes[0], "continuous", "f(r, B) model"), (axes[1], "r_only", "r-only model")):
        pred = np.array([c["predictions"][f"f_{model}"] for c in cells])
        for c, p, o in zip(cells, pred, obs_f):
            ax.plot(p, o, marker=MARKERS[c["replicates"]], color=b_color(c["replicates"]), linestyle="none",
                    markersize=6, markeredgecolor="white", markeredgewidth=.6)
        ax.plot([.85, 1.9], [.85, 1.9], color=INK_2, linewidth=1, linestyle="--")
        ax.set_xlim(.85, 1.9)
        ax.set_ylim(.85, 1.9)
        ax.set_xlabel("Predicted width inflation (frozen)")
        ax.set_title(f"{title}: f RMSE {ev[model]['f']['rmse']:.3f}", fontsize=10, loc="left")
        tidy(ax)
    axes[0].set_ylabel("Observed width inflation")
    ax = axes[2]
    pred = np.array([c["predictions"]["coverage_continuous"] for c in cells])
    for c, p, o, (lo, hi) in zip(cells, pred, obs_c, ci):
        ax.errorbar(100*p, 100*o, yerr=[[100*(o-lo)], [100*(hi-o)]], color=b_color(c["replicates"]),
                    marker=MARKERS[c["replicates"]], markersize=5.5, elinewidth=.8, capsize=0, linestyle="none",
                    markeredgecolor="white", markeredgewidth=.6)
    ax.plot([85, 100], [85, 100], color=INK_2, linewidth=1, linestyle="--")
    ax.axhline(100*TOLERANCE, color=INK_2, linewidth=.8, linestyle=":")
    ax.axvline(100*TOLERANCE, color=INK_2, linewidth=.8, linestyle=":")
    ax.set_xlim(85, 100)
    ax.set_ylim(85, 100.5)
    ax.set_xlabel("Predicted coverage, f(r, B) model (%)")
    ax.set_ylabel("Observed coverage (%), 95% CP bars")
    ax.set_title(f"Coverage RMSE {100*ev['continuous']['coverage']['rmse']:.2f} pt "
                 f"(r-only {100*ev['r_only']['coverage']['rmse']:.2f})", fontsize=10, loc="left")
    tidy(ax)
    handles = [Line2D([], [], color=b_color(b), marker=MARKERS[b], linestyle="none", label=f"B={b}")
               for b in (50, 100, 200, 400, 800)]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"Held-out prediction accuracy ({len(cells)} untested cells, seed {held['protocol']['seed']}, "
                 f"predictions frozen in advance)", x=.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, .07, 1, .94))
    fig.savefig(folder/"heldout_prediction.png", dpi=200)
    plt.close(fig)


def rules_figure(held, folder):
    rules = held["rules"]
    fig, axes = plt.subplots(1, 5, figsize=(15, 4.4), sharey=True)
    grid = np.linspace(.8, 2.55, 100)
    shapes = {"clipped_normal": "o", "bernoulli": "s", "beta": "^"}
    colors = {"clipped_normal": "#257de0", "bernoulli": "#f47230", "beta": "#00b894"}
    dodge = {"clipped_normal": -.025, "bernoulli": 0, "beta": .025}
    for ax, b in zip(axes, (50, 100, 200, 400, 800)):
        cov = coverage_from_f(width_model(rules["continuous"]["params"], grid, b), rules["continuous"]["k"])
        ax.plot(grid, 100*cov, color=INK_2, linewidth=1.5)
        ax.axhspan(80, 100*TOLERANCE, color="#efefef", zorder=0)
        ax.axhline(90, color=INK_2, linewidth=.8, linestyle=":")
        ax.axvline(UNIVERSAL, color=INK, linewidth=1, linestyle="--")
        thr = rules["b_threshold"]["a"]*b**rules["b_threshold"]["k"]
        ax.axvline(thr, color="#6a4ce2", linewidth=1.5)
        for c in held["cells"]:
            if c["replicates"] != b or c["block"] != "A_fixed_mu":
                continue
            o = c["final"]["deconvolution"]
            lo, hi = o["coverage_95_percent_interval"]
            ax.errorbar(c["r"]+dodge[c["distribution"]], 100*o["coverage"],
                        yerr=[[100*(o["coverage"]-lo)], [100*(hi-o["coverage"])]], color=colors[c["distribution"]],
                        marker=shapes[c["distribution"]], markersize=5.5, elinewidth=.8, capsize=0, linestyle="none")
        ax.set_title(f"B={b}  (r*(B)={thr:.2f})", fontsize=10, loc="left")
        ax.set_xlabel("Noise ratio r")
        ax.set_ylim(84, 100.5)
        tidy(ax)
    axes[0].set_ylabel("Deconvolution coverage (%), 95% CP bars")
    handles = [Line2D([], [], color=colors[d], marker=shapes[d], linestyle="none", label=DIST_LABEL[d]) for d in shapes]
    handles += [Line2D([], [], color=INK, linestyle="--", label="universal r ≤ 1.3"),
                Line2D([], [], color="#6a4ce2", linewidth=1.5, label="B-dependent r*(B) = a·B^k"),
                Line2D([], [], color=INK_2, linewidth=1.5, label="f(r, B) model coverage"),
                matplotlib.patches.Patch(color="#efefef", label="acceptable: coverage ≤ 92%")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8.5)
    fig.suptitle("Held-out block A (μ = 0.5 fixed, n recalibrated to hit each r): the transition moves with B",
                 x=.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, .08, 1, .94))
    fig.savefig(folder/"heldout_rules.png", dpi=200)
    plt.close(fig)


def mu_figure(held, folder):
    tests = held["evaluation"]["mu_invariance"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    colors = {1.15: "#6aabf1", 1.5: "#2370cd", 1.9: "#0e3d7e"}
    for ax, dist in zip(axes, ("clipped_normal", "bernoulli")):
        for t in tests:
            if t["distribution"] != dist:
                continue
            mus = sorted(float(m) for m in t["f_by_mu"])
            fs = [t["f_by_mu"][str(m) if str(m) in t["f_by_mu"] else m] for m in mus]
            se = [t["f_se_by_mu"][str(m) if str(m) in t["f_se_by_mu"] else m] for m in mus]
            ls = "-" if t["replicates"] == 100 else "--"
            ax.errorbar(mus, fs, yerr=[2*s for s in se], color=colors[t["target_r"]], marker=MARKERS[t["replicates"]],
                        linestyle=ls, linewidth=1.5, capsize=0, elinewidth=.8)
        ax.set_xscale("log")
        ax.set_xticks([.2, .5, 2])
        ax.set_xticklabels(["0.2", "0.5", "2"])
        ax.minorticks_off()
        ax.set_xlim(.15, 2.7)
        smallest = min(min(t["n_by_mu"].values()) for t in tests if t["distribution"] == dist)
        ax.text(2, .985, f"smallest n = {smallest}", fontsize=8, color=INK_2, ha="center", va="top")
        ax.set_xlabel("Privacy level μ (n changes with μ to keep r fixed)")
        ax.set_title(DIST_LABEL[dist], fontsize=10, loc="left")
        tidy(ax)
    axes[0].set_ylabel("Width inflation f (bars: ±2 SE)")
    handles = [Line2D([], [], color=c, linewidth=2, label=f"r ≈ {r}") for r, c in colors.items()]
    handles += [Line2D([], [], color=INK_2, marker=MARKERS[100], linestyle="-", label="B=100"),
                Line2D([], [], color=INK_2, marker=MARKERS[400], linestyle="--", label="B=400")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    spread = max(t["f_spread"] for t in tests)
    fig.suptitle(f"At fixed (B, r), changing μ moves f by at most {spread:.3f}, even where μ = 2 forces n below 100",
                 x=.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, .08, 1, .94))
    fig.savefig(folder/"heldout_mu_invariance.png", dpi=200)
    plt.close(fig)


def mechanism_figure(mech, folder):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    styles = {"default": ("#257de0", "o", "default penalty 0.1"),
              "scaled": ("#f47230", "s", "penalty 0.1·B/200 (same per-replicate weight)"),
              "weak": ("#00b894", "^", "penalty 1e-4")}
    for ax, metric, label in ((axes[0], "width_over_oracle", "Width inflation f"),
                              (axes[1], "coverage", "Coverage (%)")):
        for target, ls in ((1.15, "-"), (1.9, "--")):
            for v, (color, marker, name) in styles.items():
                row = sorted((c for c in mech["cells"] if c["target_r"] == target), key=lambda c: c["replicates"])
                bs = [c["replicates"] for c in row]
                ys = [c["variants"][v][metric]*(100 if metric == "coverage" else 1) for c in row]
                ax.plot(bs, ys, color=color, marker=marker, linestyle=ls, linewidth=1.5)
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 200, 400, 800])
        ax.set_xticklabels(["50", "100", "200", "400", "800"])
        ax.minorticks_off()
        ax.set_xlabel("Bootstrap replicates B (μ = 0.5, n set so r is fixed)")
        ax.set_ylabel(label)
        tidy(ax)
    axes[1].axhline(90, color=INK_2, linewidth=.8, linestyle=":")
    axes[0].axhline(1, color=INK_2, linewidth=.8, linestyle=":")
    handles = [Line2D([], [], color=c, marker=m, label=n) for c, m, n in styles.values()]
    handles += [Line2D([], [], color=INK_2, linestyle="-", label="r ≈ 1.15"),
                Line2D([], [], color=INK_2, linestyle="--", label="r ≈ 1.9")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("Mechanism check (exploratory): the fixed penalty explains most of the B dependence",
                 x=.01, ha="left", fontsize=12)
    fig.text(.01, .9, f"Same private releases refitted with three penalties; clipped normal, {mech['trials']:,} trials "
                      f"per point, seed {mech['seed']}", fontsize=8.5, color=INK_2)
    fig.tight_layout(rect=(0, .08, 1, .9))
    fig.savefig(folder/"heldout_penalty_mechanism.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=Path("benchmarks/coverage_rules_frozen.json"))
    parser.add_argument("--heldout", type=Path, default=Path("benchmarks/coverage_heldout.json"))
    parser.add_argument("--mechanism", type=Path, default=Path("benchmarks/coverage_penalty_mechanism.json"))
    parser.add_argument("--folder", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()
    frozen, held = json.loads(args.frozen.read_text()), json.loads(args.heldout.read_text())
    args.folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK_2})
    inflation_figure(frozen, held, args.folder)
    prediction_figure(held, args.folder)
    rules_figure(held, args.folder)
    mu_figure(held, args.folder)
    if args.mechanism.exists():
        mechanism_figure(json.loads(args.mechanism.read_text()), args.folder)
    print(f"wrote heldout_*.png to {args.folder}")


if __name__ == "__main__":
    main()
