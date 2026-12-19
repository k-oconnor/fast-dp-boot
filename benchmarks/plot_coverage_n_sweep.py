"""Plot benchmarks/coverage_n_sweep.json (requires matplotlib, not a package dependency).

Run from the repository root after benchmarks.coverage_n_sweep:
    python -m benchmarks.plot_coverage_n_sweep
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, TwoSlopeNorm, to_rgb  # noqa: E402
import numpy as np  # noqa: E402

from benchmarks.plot_coverage_mu_sweep import AXIS, GRID, INK, INK_2  # noqa: E402

# Reference palette (dataviz skill): blue <-> red diverging with a gray midpoint; blue sequential ramp.
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f6b3b3", "#ec4647", "#b32a2b"])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
CATEGORICAL = ["#257de0", "#f47230", "#00b894"]
N_MARKERS = {500: "o", 2000: "s", 10000: "^"}
METHODS = {"asymptotic": "Asymptotic (Algorithm 2)", "deconvolution": "Deconvolution"}


def ink_for(rgba):
    r, g, b = (c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4 for c in to_rgb(rgba))
    return "white" if .2126*r + .7152*g + .0722*b < .35 else INK


def heatmap(ax, values, labels, ns, bs, cmap, norm, title, show_n=True):
    image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(ns)):
        for j in range(len(bs)):
            if np.isfinite(values[i, j]):
                ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=8.5,
                        color=ink_for(cmap(norm(values[i, j]))), linespacing=1.3)
    ax.set_xticks(range(len(bs)), [f"B={b}" for b in bs])
    ax.set_yticks(range(len(ns)), [f"n={n:,}" for n in ns] if show_n else [""]*len(ns))
    ax.tick_params(length=0, colors=INK_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(len(bs)+1)-.5, minor=True)
    ax.set_yticks(np.arange(len(ns)+1)-.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    return image


def table(cells, ns, bs, mu, fn):
    lookup = {(c["n"], c["replicates"], c["mu"]): c for c in cells if "summary" in c}
    return np.array([[fn(lookup[(n, b, mu)]) if (n, b, mu) in lookup else np.nan for b in bs] for n in ns])


def coverage_figure(data, folder):
    ns, bs, mus = data["grid"]["n"], data["grid"]["replicates"], data["grid"]["mu"]
    target = 1 - data["fixed"]["alpha"]
    norm = TwoSlopeNorm(vmin=target-.1, vcenter=target, vmax=target+.1)
    fig, axes = plt.subplots(2, len(mus), figsize=(9.5, 7), dpi=200, squeeze=False)
    for row, (key, name) in enumerate(METHODS.items()):
        for col, mu in enumerate(mus):
            cov = table(data["cells"], ns, bs, mu, lambda c: c["summary"][key]["coverage"])
            ci = table(data["cells"], ns, bs, mu, lambda c: c["summary"][key]["coverage_95_percent_interval"][0])
            hi = table(data["cells"], ns, bs, mu, lambda c: c["summary"][key]["coverage_95_percent_interval"][1])
            ratio = table(data["cells"], ns, bs, mu, lambda c: c["analysis"]["noise_sd_over_sampling_sd"])
            labels = [[f"{cov[i, j]:.1%}\n[{100*ci[i, j]:.1f}–{100*hi[i, j]:.1f}]\nr = {ratio[i, j]:.2f}"
                       for j in range(len(bs))] for i in range(len(ns))]
            image = heatmap(axes[row, col], cov, labels, ns, bs, DIVERGING.reversed(), norm,
                            f"{name}, μ = {mu:g}", show_n=col == 0)
    bar = fig.colorbar(image, ax=axes, shrink=.6, pad=.02)
    bar.set_label("Empirical coverage (gray = 90% target; blue = over, red = under)", color=INK_2)
    bar.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    bar.outline.set_visible(False)
    fig.suptitle(f"Coverage by n × B × μ ({data['trials']:,} trials per cell; brackets: 95% Clopper–Pearson; "
                 "r = noise sd ÷ sampling sd)", x=.01, ha="left", fontsize=10.5, color=INK)
    fig.savefig(folder / "n_sweep_coverage_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def width_figure(data, folder):
    ns, bs, mus = data["grid"]["n"], data["grid"]["replicates"], data["grid"]["mu"]
    fig, axes = plt.subplots(2, len(mus), figsize=(9.5, 6.6), dpi=200, squeeze=False)
    rows = [("deconv. width ÷ no-noise width", SEQUENTIAL, LogNorm(vmin=.9, vmax=4.5),
             lambda c: c["analysis"]["deconvolution"]["mean_width_over_noise_free"], "{:.2f}×", "inflation"),
            ("deconv. ÷ asymptotic width", DIVERGING, TwoSlopeNorm(vmin=.6, vcenter=1, vmax=1.4),
             lambda c: c["summary"]["deconvolution"]["mean_width"]/c["summary"]["asymptotic"]["mean_width"],
             "{:.2f}", "advantage")]
    for row, (name, cmap, norm, fn, fmt, kind) in enumerate(rows):
        for col, mu in enumerate(mus):
            values = table(data["cells"], ns, bs, mu, fn)
            width = table(data["cells"], ns, bs, mu, lambda c: c["summary"]["deconvolution"]["mean_width"])
            labels = [[f"{fmt.format(values[i, j])}\nwidth {width[i, j]:.4f}" for j in range(len(bs))]
                      for i in range(len(ns))]
            image = heatmap(axes[row, col], values, labels, ns, bs, cmap, norm, f"μ = {mu:g}: {name}",
                            show_n=col == 0)
        bar = fig.colorbar(image, ax=axes[row, :], shrink=.85, pad=.02)
        bar.outline.set_visible(False)
        if kind == "inflation":
            bar.set_ticks([1, 1.5, 2, 3, 4], labels=["1", "1.5", "2", "3", "4"])
            bar.set_label("× no-noise 90% width\n(1 = what 90% needs)", color=INK_2)
        else:
            bar.set_label("< 1: deconvolution narrower (blue)\n> 1: wider (red)", color=INK_2)
    fig.suptitle("Interval width: inflation and deconvolution's advantage over the asymptotic interval",
                 x=.01, ha="left", fontsize=10.5, color=INK)
    fig.savefig(folder / "n_sweep_width_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def collapse_figure(data, folder):
    bs = data["grid"]["replicates"]
    target = 1 - data["fixed"]["alpha"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)
    cells = [c for c in data["cells"] if "summary" in c]
    for ax, (fn, ylabel) in zip(axes, [
            (lambda c: c["summary"]["deconvolution"]["coverage"], "Deconvolution coverage"),
            (lambda c: c["analysis"]["deconvolution"]["mean_width_over_noise_free"],
             "Deconvolution width ÷ no-noise width")]):
        for color, b in zip(CATEGORICAL, bs):
            group = sorted((c for c in cells if c["replicates"] == b),
                           key=lambda c: c["analysis"]["noise_sd_over_sampling_sd"])
            x = [c["analysis"]["noise_sd_over_sampling_sd"] for c in group]
            ax.plot(x, [fn(c) for c in group], color=color, linewidth=1.5, alpha=.55, zorder=2)
            for c, xi in zip(group, x):
                ax.plot(xi, fn(c), marker=N_MARKERS.get(c["n"], "D"), color=color, markersize=7,
                        markeredgecolor="white", markeredgewidth=1.2, linestyle="none", zorder=3)
        ax.axvspan(.1, 1.3, color="#efefef", zorder=0)
        ax.set_xscale("log")
        ax.set_xticks([.2, .5, 1, 1.3, 2, 5, 9], ["0.2", "0.5", "1", "1.3", "2", "5", "9"])
        ax.minorticks_off()
        ax.set_xlim(.15, 11)
        ax.set_xlabel("r = per-replicate noise sd ÷ sampling sd  (∝ √B / (√n·μ))", color=INK_2)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK_2, length=0)
    axes[0].axhline(target, color=INK_2, linestyle="--", linewidth=1.2)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axes[0].text(3.2, target-.003, "90% target", color=INK_2, va="top", fontsize=9)
    axes[0].text(.17, .985, "shaded: r ≤ 1.3", color=INK_2, va="top", fontsize=9)
    axes[1].axhline(1, color=INK_2, linestyle=":", linewidth=1.2)
    axes[1].set_yscale("log")
    axes[1].set_yticks([1, 1.5, 2, 3, 4], ["1", "1.5", "2", "3", "4"])
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, linewidth=2, label=f"B={b}") for c, b in zip(CATEGORICAL, bs)]
    handles += [Line2D([], [], marker=m, color=INK_2, linestyle="none", markersize=7, label=f"n={n:,}")
                for n, m in N_MARKERS.items() if n in data["grid"]["n"]]
    axes[1].legend(handles=handles, frameon=False, loc="upper left", labelcolor=INK, fontsize=9, ncol=2)
    fig.suptitle("All 18 cells against the noise ratio r (both μ values): near-nominal when r ≲ 1.3; "
                 "at equal r, larger B is better", x=.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(folder / "n_sweep_noise_ratio.png")
    plt.close(fig)


def cost_figure(data, folder):
    ns, bs, mus = data["grid"]["n"], data["grid"]["replicates"], data["grid"]["mu"]
    cells = data["cells"]

    def pooled(fn, reduce=np.mean):
        return np.array([[reduce([fn(c) for c in cells if "summary" in c and c["n"] == n and c["replicates"] == b])
                          for b in bs] for n in ns])
    panels = [
        ("Release median (ms)", pooled(lambda c: 1e3*c["timing"]["release_seconds"]["median"]), "{:.2f}"),
        ("Deconvolution fit median (ms)", pooled(lambda c: 1e3*c["timing"]["fit_seconds"]["median"]), "{:.2f}"),
        ("Traced peak per trial (MiB)", pooled(lambda c: c["memory"]["traced_peak_per_trial_bytes"]/2**20, max),
         "{:.1f}"),
        ("Process peak RSS (MiB)", pooled(lambda c: c["memory"]["peak_rss_bytes"]/2**20, max), "{:.0f}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=200)
    for ax, (title, values, fmt) in zip(axes, panels):
        norm = LogNorm(vmin=max(values.min()*.8, 1e-3), vmax=values.max()*1.05)
        labels = [[fmt.format(values[i, j]) for j in range(len(bs))] for i in range(len(ns))]
        heatmap(ax, values, labels, ns, bs, SEQUENTIAL, norm, title)
    env = data["environment"]
    fig.suptitle(f"Single-threaded cost by n × B (time: mean of the two μ medians; memory: max over μ). "
                 f"{env['processor']}, Python {env['python']} "
                 f"{'x86_64 via Rosetta 2' if env.get('rosetta_translated') == '1' else env['machine']}",
                 x=.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(folder / "n_sweep_cost_heatmap.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/coverage_n_sweep.json"))
    parser.add_argument("--folder", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    args.folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK_2})
    coverage_figure(data, args.folder)
    width_figure(data, args.folder)
    collapse_figure(data, args.folder)
    cost_figure(data, args.folder)
    print("wrote", ", ".join(str(args.folder/f) for f in (
        "n_sweep_coverage_heatmap.png", "n_sweep_width_heatmap.png", "n_sweep_noise_ratio.png",
        "n_sweep_cost_heatmap.png")))


if __name__ == "__main__":
    main()
