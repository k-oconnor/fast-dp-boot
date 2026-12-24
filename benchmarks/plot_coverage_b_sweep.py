"""Plot benchmarks/coverage_b_sweep.json (requires matplotlib, not a package dependency).

Run from the repository root after benchmarks.coverage_b_sweep:
    python -m benchmarks.plot_coverage_b_sweep
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
import numpy as np  # noqa: E402

from benchmarks.plot_coverage_mu_sweep import AXIS, GRID, INK, INK_2, SERIES  # noqa: E402

MU_STYLE = {.3: dict(linestyle="-", fill=True), 1.: dict(linestyle="--", fill=False)}


def frame(ax, bs, xlabel=True):
    ax.set_xscale("log")
    ax.set_xticks(bs)
    ax.set_xticklabels([str(b) for b in bs])
    ax.minorticks_off()
    ax.set_xlim(min(bs)/1.35, max(bs)*1.35)
    if xlabel:
        ax.set_xlabel("Bootstrap replicates B (log scale)", color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0)


def by_mu(cells):
    out = {}
    for c in cells:
        if "summary" in c:
            out.setdefault(c["mu"], []).append(c)
    return {mu: sorted(v, key=lambda c: c["replicates"]) for mu, v in sorted(out.items())}


def coverage_figure(data, groups, folder):
    bs, fixed = data["grid"]["replicates"], data["fixed"]
    fig, axes = plt.subplots(1, len(groups), figsize=(10, 4.4), dpi=200, sharey=True)
    dodge = {"asymptotic": 1/1.05, "deconvolution": 1.05}
    for ax, (mu, cells) in zip(np.atleast_1d(axes), groups.items()):
        ax.axhline(1-fixed["alpha"], color=INK_2, linestyle="--", linewidth=1.2, zorder=1)
        for key, (color, marker, label) in SERIES.items():
            b = np.array([c["replicates"] for c in cells])*dodge[key]
            cov = np.array([c["summary"][key]["coverage"] for c in cells])
            ci = np.array([c["summary"][key]["coverage_95_percent_interval"] for c in cells])
            ax.errorbar(b, cov, yerr=[cov-ci[:, 0], ci[:, 1]-cov], color=color, marker=marker, markersize=6.5,
                        linewidth=2, elinewidth=2, capsize=0, markeredgecolor="white", markeredgewidth=1.3,
                        label=label, zorder=3)
        frame(ax, bs)
        sd = ", ".join(f"{c['noise_sd']:.4f}" for c in (cells[0], cells[-1]))
        ax.set_title(f"μ = {mu:g}   (noise sd {sd} at B={bs[0]}…{bs[-1]})", loc="left", fontsize=10, color=INK)
    first = np.atleast_1d(axes)[0]
    first.set_ylim(.85, 1.005)
    first.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    first.set_ylabel("Empirical coverage of true mean")
    first.text(bs[0]/1.3, 1-fixed["alpha"]-.003, "90% target", color=INK_2, va="top", fontsize=9)
    first.legend(frameon=False, loc="lower right", labelcolor=INK)
    fig.suptitle(f"Coverage vs. B by privacy level (bars: 95% Clopper–Pearson; n={fixed['n']}, "
                 f"{data['trials']:,} trials per cell, matched datasets)", x=.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(folder / "b_sweep_coverage.png")
    plt.close(fig)


def width_figure(data, groups, folder):
    bs, fixed = data["grid"]["replicates"], data["fixed"]
    fig, axes = plt.subplots(1, len(groups), figsize=(10, 4.4), dpi=200, sharey=True)
    top = max(c["summary"][k]["mean_width"] for cells in groups.values() for c in cells for k in SERIES)
    for ax, (mu, cells) in zip(np.atleast_1d(axes), groups.items()):
        reference = cells[0]["analysis"]["noise_free_width"]
        ax.axhline(reference, color=INK_2, linestyle=":", linewidth=1.2, zorder=1)
        for key, (color, marker, label) in SERIES.items():
            b = [c["replicates"] for c in cells]
            w = [c["summary"][key]["mean_width"] for c in cells]
            ax.plot(b, w, color=color, marker=marker, markersize=6.5, linewidth=2, markeredgecolor="white",
                    markeredgewidth=1.3, label=label, zorder=3)
            for x, y in ((b[0], w[0]), (b[-1], w[-1])):
                ax.annotate(f"{y:.4f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center",
                            va="bottom", color=INK, fontsize=8.5)
        frame(ax, bs)
        ax.set_title(f"μ = {mu:g}", loc="left", fontsize=10, color=INK)
    first = np.atleast_1d(axes)[0]
    first.set_ylim(0, top*1.15)
    first.set_ylabel("Mean 90% interval width")
    first.text(bs[0]/1.3, cells[0]["analysis"]["noise_free_width"]-.0012,
               f"no-noise 90% width ({cells[0]['analysis']['noise_free_width']:.4f})",
               color=INK_2, va="top", fontsize=9)
    first.legend(frameon=False, loc="lower right", labelcolor=INK)
    fig.suptitle(f"Mean interval width vs. B by privacy level (n={fixed['n']}, {data['trials']:,} trials per cell)",
                 x=.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(folder / "b_sweep_width.png")
    plt.close(fig)


def inflation_figure(data, groups, folder):
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    ax.axhline(1, color=INK_2, linestyle=":", linewidth=1.2, zorder=1)
    for key, (color, marker, label) in SERIES.items():
        for mu, cells in groups.items():
            style = MU_STYLE.get(mu, dict(linestyle="-.", fill=True))
            x = [c["analysis"]["noise_sd_over_sampling_sd"] for c in cells]
            y = [c["analysis"][key]["mean_width_over_noise_free"] for c in cells]
            ax.plot(x, y, color=color, marker=marker, markersize=7, linewidth=1.8, linestyle=style["linestyle"],
                    markerfacecolor=color if style["fill"] else "white", markeredgecolor=color,
                    markeredgewidth=1.5, label=f"{label}, μ={mu:g}", zorder=3)
    # Both methods share x within a cell: label each cell once, under its lower marker.
    for cells in groups.values():
        for c in cells:
            a = c["analysis"]
            low = min(a[k]["mean_width_over_noise_free"] for k in SERIES)
            ax.annotate(f"B={c['replicates']}", (a["noise_sd_over_sampling_sd"], low), xytext=(0, -10),
                        textcoords="offset points", ha="center", va="top", color=INK_2, fontsize=7.5)
    ax.set_xscale("log")
    ticks = [.5, 1, 2, 4, 6]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.text(2.3, .97, "1.0 = no-noise width\n(what 90% coverage needs here)", color=INK_2, fontsize=8.5, va="top")
    ax.set_xlabel("Per-replicate noise sd ÷ sampling sd of the mean  (= 1.125·√B / (n·μ·σ_mean))", color=INK_2)
    ax.set_ylabel("Mean width ÷ no-noise width")
    ax.set_ylim(.8, None)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=8.5)
    ax.set_title("Width inflation vs. per-replicate noise level: raising B raises noise per replicate\n"
                 "(solid = μ 0.3, dashed/hollow = μ 1.0; points labeled by B)", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(folder / "b_sweep_width_inflation.png")
    plt.close(fig)


def runtime_figure(data, csv_path, folder):
    bs = data["grid"]["replicates"]
    rows = list(csv.DictReader(csv_path.open()))
    stages = {"release_seconds": ("#257de0", "o", "Release (bootstrap_mean)"),
              "fit_seconds": ("#f47230", "s", "Deconvolution fit (deconvolve)"),
              "asymptotic_seconds": ("#00b894", "^", "Asymptotic interval")}
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=200)
    for stage, (color, marker, label) in stages.items():
        med, lo, hi = [], [], []
        for b in bs:
            v = 1e3*np.array([float(r[stage]) for r in rows if int(r["replicates"]) == b])
            med.append(np.median(v)), lo.append(np.quantile(v, .1)), hi.append(np.quantile(v, .9))
        med, lo, hi = map(np.array, (med, lo, hi))
        ax.errorbar(bs, med, yerr=[med-lo, hi-med], color=color, marker=marker, markersize=6.5, linewidth=2,
                    elinewidth=1.5, capsize=0, markeredgecolor="white", markeredgewidth=1.3, label=label, zorder=3)
        ax.annotate(f"{med[-1]:.2f} ms", (bs[-1], med[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=8.5)
    frame(ax, bs)
    ax.set_xlim(min(bs)/1.35, max(bs)*2.2)
    ax.set_yscale("log")
    ax.set_ylim(.1, 12)
    ax.set_yticks([.1, .2, .5, 1, 2, 5, 10])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_ylabel("Median time per trial, ms (log; bars p10–p90)")
    ax.legend(frameon=False, loc="center right", labelcolor=INK, fontsize=9)
    env = data["environment"]
    ax.set_title(f"Single-threaded runtime vs. B (pooled over μ, {2*data['trials']:,} trials per B)\n"
                 f"{env['processor']}, Python {env['python']} "
                 f"{'x86_64 via Rosetta 2' if env.get('rosetta_translated') == '1' else env['machine']}, "
                 f"NumPy {env['numpy']}", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(folder / "b_sweep_runtime.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/coverage_b_sweep.json"))
    parser.add_argument("--folder", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    groups = by_mu(data["cells"])
    args.folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK_2})
    coverage_figure(data, groups, args.folder)
    width_figure(data, groups, args.folder)
    inflation_figure(data, groups, args.folder)
    runtime_figure(data, Path(data["trials_csv"]), args.folder)
    print("wrote", ", ".join(str(args.folder/f) for f in ("b_sweep_coverage.png", "b_sweep_width.png",
                                                          "b_sweep_width_inflation.png", "b_sweep_runtime.png")))


if __name__ == "__main__":
    main()
