"""Plot benchmarks/coverage_mu_sweep.json (requires matplotlib, not a package dependency).

Run from the repository root after benchmarks.coverage_mu_sweep:
    python -m benchmarks.plot_coverage_mu_sweep
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.stats import norm  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-2 on a white surface.
SERIES = {"asymptotic": ("#257de0", "o", "Asymptotic (Algorithm 2)"),
          "deconvolution": ("#f47230", "s", "Deconvolution")}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def noise_free_width(n, alpha):
    """Normal-approximation 90% width of the sample mean of clip(N(.5,1),0,1), no privacy noise."""
    second = quad(lambda x: x*x*norm.pdf(x, .5, 1.), 0, 1)[0] + norm.sf(1, .5, 1.)
    return 2*norm.ppf(1-alpha/2)*np.sqrt((second - .25)/n)


def style(ax, mus, sds):
    ax.set_xscale("log")
    ax.set_xticks(mus)
    ax.set_xticklabels([f"{m:g}\nσ={s:.4f}" for m, s in zip(mus, sds)])
    ax.minorticks_off()
    ax.set_xlim(min(mus)/1.6, max(mus)*1.6)
    ax.set_xlabel("Privacy level μ (smaller μ = more noise; σ = Gaussian noise sd)", color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/coverage_mu_sweep.json"))
    parser.add_argument("--folder", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    settings = sorted((s for s in data["settings"] if "summary" in s), key=lambda s: s["mu"])
    mus = [s["mu"] for s in settings]
    sds = [s["noise_sd"] for s in settings]
    fixed, trials = data["fixed"], data["trials"]
    subtitle = (f"n={fixed['n']}, B={fixed['replicates']}, {trials:,} trials per μ, "
                f"seed {fixed['seed']} (same datasets at every μ)")
    args.folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK_2})
    dodge = {"asymptotic": 1/1.04, "deconvolution": 1.04}

    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=200)
    target = 1 - fixed["alpha"]
    ax.axhline(target, color=INK_2, linestyle="--", linewidth=1.2, zorder=1)
    ax.text(min(mus)/1.5, target - .003, f"{target:.0%} target", color=INK_2, ha="left", va="top")
    for key, (color, marker, label) in SERIES.items():
        cov = np.array([s["summary"][key]["coverage"] for s in settings])
        ci = np.array([s["summary"][key]["coverage_95_percent_interval"] for s in settings])
        x = np.array(mus)*dodge[key]
        ax.errorbar(x, cov, yerr=[cov-ci[:, 0], ci[:, 1]-cov], color=color, marker=marker, markersize=7,
                    linewidth=2, capsize=0, elinewidth=2, markeredgecolor="white", markeredgewidth=1.5,
                    label=label, zorder=3)
        left = key == "asymptotic"
        other = [s["summary"]["asymptotic"]["coverage"] for s in settings]
        for xi, c, o in zip(x, cov, other):
            up = left or c > o  # deconvolution label goes above only when it sits above asymptotic
            ax.annotate(f"{c:.1%}", (xi, c), xytext=(-6 if left else 6, 8 if up else -8),
                        textcoords="offset points", ha="right" if left else "left",
                        va="bottom" if up else "top", color=INK, fontsize=9)
    style(ax, mus, sds)
    ax.set_ylim(.85, 1.0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_ylabel("Empirical coverage of true mean")
    ax.set_title("Coverage vs. privacy level (bars: 95% Clopper–Pearson)\n" + subtitle,
                 loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(args.folder / "coverage_vs_mu.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=200)
    reference = noise_free_width(fixed["n"], fixed["alpha"])
    ax.axhline(reference, color=INK_2, linestyle=":", linewidth=1.2, zorder=1)
    ax.text(min(mus)/1.5, reference - .0008, f"no-noise normal-approx.\n90% width ({reference:.4f})",
            color=INK_2, ha="left", va="top", fontsize=9)
    for key, (color, marker, label) in SERIES.items():
        width = [s["summary"][key]["mean_width"] for s in settings]
        ax.plot(mus, width, color=color, marker=marker, markersize=7, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)
        above = key == "asymptotic"
        for m, w in zip(mus, width):
            ax.annotate(f"{w:.4f}", (m, w), xytext=(0, 10 if above else -11), textcoords="offset points",
                        ha="center", va="bottom" if above else "top", color=INK, fontsize=9)
    style(ax, mus, sds)
    ax.set_ylim(0, 1.18*max(s["summary"]["asymptotic"]["mean_width"] for s in settings))
    ax.set_ylabel("Mean 90% interval width")
    ax.set_title("Mean interval width vs. privacy level\n" + subtitle, loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(args.folder / "width_vs_mu.png")
    plt.close(fig)
    print(f"wrote {args.folder/'coverage_vs_mu.png'} and {args.folder/'width_vs_mu.png'}")


if __name__ == "__main__":
    main()
