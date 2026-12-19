"""Plot benchmarks/coverage_validation.json (requires matplotlib, not a package dependency).

Run from the repository root after benchmarks.coverage_validation:
    python -m benchmarks.plot_coverage_validation
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
import numpy as np  # noqa: E402

from benchmarks.plot_coverage_mu_sweep import AXIS, GRID, INK, INK_2  # noqa: E402
from benchmarks.plot_coverage_n_sweep import CATEGORICAL, DIVERGING, heatmap  # noqa: E402

ARM_STYLE = {(100, .5): ("#257de0", "o", "B=100, μ=0.5"), (400, 1.): ("#f47230", "s", "B=400, μ=1.0")}
DIST_COLORS = dict(zip(("clipped_normal", "bernoulli", "beta"), CATEGORICAL))


def tidy(ax):
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0)


def arm_cells(cells, name, arm):
    return sorted((c for c in cells if c["distribution"] == name and (c["replicates"], c["mu"]) == arm),
                  key=lambda c: c["r"])


def coverage_figure(data, folder):
    cells = [c for c in data["cells"] if "summary" in c]
    names = list(data["distributions"])
    fig, axes = plt.subplots(1, len(names), figsize=(14, 4.6), dpi=200, sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        ax.axvspan(.7, data["rule"]["threshold"], color="#efefef", zorder=0)
        ax.axhline(.9, color=INK_2, linestyle="--", linewidth=1.2, zorder=1)
        for k, (arm, (color, marker, label)) in enumerate(ARM_STYLE.items()):
            group = arm_cells(cells, name, arm)
            r = np.array([c["r"] for c in group]) + (-.012 if k == 0 else .012)
            cov = np.array([c["summary"]["deconvolution"]["coverage"] for c in group])
            ci = np.array([c["summary"]["deconvolution"]["coverage_95_percent_interval"] for c in group])
            ax.errorbar(r, cov, yerr=[cov-ci[:, 0], ci[:, 1]-cov], color=color, marker=marker, markersize=6,
                        linewidth=1.8, elinewidth=1.6, capsize=0, markeredgecolor="white", markeredgewidth=1.2,
                        label=f"Deconvolution, {label}", zorder=3)
        wald = arm_cells(cells, name, (100, .5))
        ax.plot([c["r"] for c in wald], [c["nonprivate_wald"]["coverage"] for c in wald], linestyle="none",
                marker="x", color=INK_2, markersize=6, label="Non-private Wald (same data)", zorder=2)
        spec = data["distributions"][name]
        ax.set_title(f"{spec['label']}  (mean {spec['mean']:.4g}, sd {spec['sd']:.4f})", loc="left",
                     fontsize=10, color=INK)
        ax.set_xlim(.7, 2.1)
        ax.set_xlabel("r = 1.125·√B / (√n·μ·σ)  (shaded: rule predicts near-nominal)", color=INK_2)
        tidy(ax)
    first = np.atleast_1d(axes)[0]
    first.set_ylim(.85, 1.005)
    first.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    first.set_ylabel("Empirical coverage (bars: 95% Clopper–Pearson)")
    first.text(1.72, .897, "90% target", color=INK_2, va="top", fontsize=9)
    first.legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=8.5)
    fig.suptitle(f"Validation: deconvolution coverage vs. noise ratio on new distributions and seeds "
                 f"({data['trials']:,} trials per cell, seed {data['seed']})", x=.01, ha="left", fontsize=10.5,
                 color=INK)
    fig.tight_layout()
    fig.savefig(folder / "validation_coverage.png")
    plt.close(fig)


def width_figure(data, folder):
    cells = [c for c in data["cells"] if "summary" in c]
    names = list(data["distributions"])
    fig, axes = plt.subplots(1, len(names), figsize=(14, 4.4), dpi=200, sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        ax.axvspan(.7, data["rule"]["threshold"], color="#efefef", zorder=0)
        ax.axhline(1, color=INK_2, linestyle=":", linewidth=1.2, zorder=1)
        for arm, (color, marker, label) in ARM_STYLE.items():
            group = arm_cells(cells, name, arm)
            r = [c["r"] for c in group]
            ax.plot(r, [c["analysis"]["deconvolution"]["mean_width_over_noise_free"] for c in group], color=color,
                    marker=marker, markersize=6, linewidth=1.8, markeredgecolor="white", markeredgewidth=1.2,
                    zorder=3)
            ax.plot(r, [c["analysis"]["asymptotic"]["mean_width_over_noise_free"] for c in group], color=color,
                    marker=marker, markersize=6, linewidth=1.4, linestyle="--", markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=1.3, zorder=3)
        ax.set_title(data["distributions"][name]["label"], loc="left", fontsize=10, color=INK)
        ax.set_xlim(.7, 2.1)
        ax.set_xlabel("r = 1.125·√B / (√n·μ·σ)", color=INK_2)
        tidy(ax)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("Mean width ÷ oracle width 2·z·σ/√n")
    first.set_ylim(.8, None)
    handles = [Line2D([], [], color=c, marker=m, linewidth=1.8, label=l) for c, m, l in ARM_STYLE.values()]
    handles += [Line2D([], [], color=INK_2, linewidth=1.8, label="Deconvolution (solid)"),
                Line2D([], [], color=INK_2, linewidth=1.4, linestyle="--", marker="o", markerfacecolor="white",
                       label="Asymptotic (dashed, hollow)")]
    first.legend(handles=handles, frameon=False, loc="upper left", labelcolor=INK, fontsize=8.5)
    fig.suptitle("Interval width relative to the non-private oracle width (1 = what 90% coverage needs)",
                 x=.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(folder / "validation_width.png")
    plt.close(fig)


def rule_figure(data, folder):
    cells = [c for c in data["cells"] if "summary" in c]
    targets = data["targets"]
    rows = [(name, arm) for name in data["distributions"] for arm in ARM_STYLE]
    values = np.full((len(rows), len(targets)), np.nan)
    labels = [["" for _ in targets] for _ in rows]
    for i, (name, arm) in enumerate(rows):
        for c in arm_cells(cells, name, arm):
            j = targets.index(c["target_r"])
            values[i, j] = c["summary"]["deconvolution"]["coverage"]
            mark = "✓" if c["rule_correct"] else "✗"
            labels[i][j] = f"{values[i, j]:.1%}\n{mark}"
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=200)
    norm = TwoSlopeNorm(vmin=.8, vcenter=.9, vmax=1.)
    image = heatmap(ax, values, labels, list(range(len(rows))), targets, DIVERGING.reversed(), norm,
                    "Deconvolution coverage by target r (✓ = rule correct, ✗ = exception)")
    ax.set_xticks(range(len(targets)), [f"r≈{t:g}" for t in targets])
    ax.set_yticks(range(len(rows)), [f"{data['distributions'][n]['label']}\n{ARM_STYLE[a][2]}" for n, a in rows])
    threshold = data["rule"]["threshold"]
    if threshold in targets:  # realized r straddles the threshold after rounding n: outline that column
        from matplotlib.patches import Rectangle
        j = targets.index(threshold)
        ax.add_patch(Rectangle((j-.5, -.5), 1, len(rows), fill=False, edgecolor=INK, linewidth=1.6,
                               linestyle="--", clip_on=False, zorder=5))
        note = (f"Left of the dashed column: predicted near-nominal; right: predicted overcover.\nDashed column: "
                f"realized r straddles {threshold} after rounding n, so its prediction varies by cell.")
    else:
        edge = len([t for t in targets if t < threshold]) - .5
        ax.axvline(edge, color=INK, linewidth=1.5)
        note = "Left of the line: predicted near-nominal; right: predicted overcover."
    ax.set_xlabel(note, color=INK_2, fontsize=8.5)
    bar = fig.colorbar(image, ax=ax, shrink=.8, pad=.02)
    bar.ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bar.set_label("gray = 90%; blue = over, red = under", color=INK_2)
    bar.outline.set_visible(False)
    acc = data["rule_accuracy"]
    fig.suptitle(f"Rule check: r ≤ {data['rule']['threshold']} → near-nominal; correct in {acc['correct']}/{acc['cells']} "
                 f"cells (observed class from the 95% CP interval vs 90%)", x=.01, ha="left", fontsize=10.5, color=INK)
    fig.savefig(folder / "validation_rule_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def cost_figure(data, folder):
    cells = [c for c in data["cells"] if "summary" in c]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=200)
    panels = [(lambda c: c["n"]*c["replicates"], lambda c: 1e3*c["timing"]["release_seconds"]["median"],
               "n·B (resampled values)", "Release median (ms)"),
              (lambda c: c["n"], lambda c: 1e3*c["timing"]["fit_seconds"]["median"], "n", "Deconvolution fit median (ms)"),
              (lambda c: c["n"]*c["replicates"], lambda c: c["memory"]["traced_peak_per_trial_bytes"]/2**20,
               "n·B (resampled values)", "Traced peak per trial (MiB)")]
    for ax, (fx, fy, xl, yl) in zip(axes, panels):
        for name, color in DIST_COLORS.items():
            for arm, (_, marker, _) in ARM_STYLE.items():
                group = [c for c in cells if c["distribution"] == name and (c["replicates"], c["mu"]) == arm]
                ax.plot([fx(c) for c in group], [fy(c) for c in group], linestyle="none", marker=marker,
                        color=color, markersize=6.5, markeredgecolor="white", markeredgewidth=1)
        ax.set_xscale("log")
        if "Release" in yl or "Traced" in yl:
            ax.set_yscale("log")
        ax.set_xlabel(xl, color=INK_2)
        ax.set_ylabel(yl)
        tidy(ax)
    handles = [Line2D([], [], color=c, marker="o", linestyle="none", label=data["distributions"][n]["label"])
               for n, c in DIST_COLORS.items() if n in data["distributions"]]
    handles += [Line2D([], [], color=INK_2, marker=m, linestyle="none", label=l) for _, m, l in ARM_STYLE.values()]
    axes[0].legend(handles=handles, frameon=False, loc="upper left", labelcolor=INK, fontsize=8.5)
    env = data["environment"]
    fig.suptitle(f"Single-threaded cost per trial (medians). {env['processor']}, Python {env['python']} "
                 f"{'x86_64 via Rosetta 2' if env.get('rosetta_translated') == '1' else env['machine']}",
                 x=.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(folder / "validation_cost.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/coverage_validation.json"))
    parser.add_argument("--folder", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    args.folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK_2})
    coverage_figure(data, args.folder)
    width_figure(data, args.folder)
    rule_figure(data, args.folder)
    cost_figure(data, args.folder)
    print("wrote", ", ".join(str(args.folder/f) for f in (
        "validation_coverage.png", "validation_width.png", "validation_rule_heatmap.png", "validation_cost.png")))


if __name__ == "__main__":
    main()
