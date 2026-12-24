"""Plot benchmarks/throughput_native.json (requires matplotlib, not a package dependency).

Run from the repository root after benchmarks.throughput:
    python -m benchmarks.plot_throughput
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

from benchmarks.plot_coverage_mu_sweep import AXIS, GRID, INK, INK_2  # noqa: E402

# Ordinal blue ramp (reference palette steps 300-700) for B; markers repeat the encoding.
B_COLORS = {50: "#6aabf1", 200: "#338ced", 500: "#1b64be", 1000: "#0e3d7e"}
B_MARKERS = {50: "o", 200: "s", 500: "^", 1000: "D"}
BACKEND = {"numpy": ("#257de0", "o", "NumPy"), "rust": ("#f47230", "s", "Rust")}
STAGE_COLORS = {"release": "#257de0", "fit": "#f47230", "intervals": "#00b894", "mass_covariance": "#f2a600"}
DATA_LABEL = {"continuous": "Continuous: clip(N(.5, 1), 0, 1), index draws",
              "discrete": "Discrete: 16 values, multinomial counts"}


def tidy(ax, grid="both"):
    ax.grid(axis=grid, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0)


def cells(result, **match):
    return [c for c in result["timing"]["cells"] if all(c[k] == v for k, v in match.items())]


def env_line(data):
    e = data["environment"]
    arch = "x86-64 under Rosetta 2" if e["rosetta_translated"] else e["machine"]
    return (f"{e['cpu']}, {e['os']}, Python {e['python']} ({arch}), NumPy {e['numpy']}, SciPy {e['scipy']}, "
            f"1 BLAS thread; median of {data['timing']['repeats']} interleaved repetitions")


def scaling_figure(data, folder):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    sizes = sorted({c["n"] for c in data["timing"]["cells"]})
    for ax, kind in zip(axes, ("continuous", "discrete")):
        for b, color in B_COLORS.items():
            row = sorted(cells(data, data=kind, replicates=b, backend="numpy"), key=lambda c: c["n"])
            if not row:
                continue
            n = [c["n"] for c in row]
            e2e = [1e3*c["stages"]["end_to_end"]["median"] for c in row]
            lo = [1e3*c["stages"]["end_to_end"]["median"] - 1e3*c["stages"]["end_to_end"]["min"] for c in row]
            hi = [1e3*c["stages"]["end_to_end"]["p95"] - 1e3*c["stages"]["end_to_end"]["median"] for c in row]
            ax.errorbar(n, e2e, yerr=[lo, hi], color=color, marker=B_MARKERS[b], markersize=6, linewidth=2,
                        capsize=0, elinewidth=1, label=f"B={b}")
            rel = [1e3*c["stages"]["release"]["median"] for c in row]
            ax.plot(n, rel, color=color, linewidth=1.2, linestyle=":", marker=B_MARKERS[b], markersize=4,
                    markerfacecolor="white")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s:,}" for s in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Sample size n", color=INK_2)
        ax.set_title(DATA_LABEL[kind], fontsize=10, color=INK, loc="left")
        tidy(ax)
    axes[0].set_ylabel("Median latency per inference (ms, log scale)")
    handles = [Line2D([], [], color=B_COLORS[b], marker=B_MARKERS[b], linewidth=2, label=f"B={b}") for b in B_COLORS]
    handles += [Line2D([], [], color=INK_2, linewidth=2, label="End-to-end (bars: min to p95)"),
                Line2D([], [], color=INK_2, linewidth=1.2, linestyle=":", marker="o", markerfacecolor="white",
                       label="Release only")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle("Inference latency vs n and B (NumPy sampling, native arm64)", x=.01, ha="left", fontsize=12)
    fig.text(.01, .91, env_line(data), fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, .08, 1, .9))
    fig.savefig(folder/"throughput_scaling.png", dpi=200)
    plt.close(fig)


def stage_figure(data, folder):
    picks = [(k, n, b) for k in ("continuous", "discrete") for n, b in ((500, 50), (2000, 200), (10000, 200),
                                                                         (100000, 200), (100000, 1000))]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    labels, totals = [], []
    parts = {"release": [], "fit": [], "intervals": []}
    for k, n, b in picks:
        c = cells(data, data=k, n=n, replicates=b, backend="numpy")[0]["stages"]
        values = dict(release=c["release"]["median"], fit=c["fit"]["median"],
                      intervals=c["deconvolution_interval"]["median"] + c["asymptotic_interval"]["median"])
        total = sum(values.values())
        for key in parts:
            parts[key].append(100*values[key]/total)
        totals.append(1e3*c["end_to_end"]["median"])
        labels.append(f"{k}\nn={n:,}\nB={b}")
    x = np.arange(len(picks))
    names = {"release": "Release (validation, sampling, noise)", "fit": "Deconvolution fit",
             "intervals": "Interval extraction (both)"}
    bottom = np.zeros(len(picks))
    for key, values in parts.items():
        ax.bar(x, values, .66, bottom=bottom, color=STAGE_COLORS[key], edgecolor="white", linewidth=2, label=names[key])
        bottom += np.array(values)
    for i, total in enumerate(totals):
        ax.text(i, 101.5, f"{total:.1f} ms", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Share of median end-to-end time (%)")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3)
    tidy(ax, "y")
    fig.suptitle("Where the time goes (NumPy sampling, native arm64, 1 BLAS thread)", x=.01, ha="left", fontsize=12)
    cov = [1e3*c["stages"]["mass_covariance"]["median"] for c in data["timing"]["cells"] if c["backend"] == "numpy"]
    fig.text(.01, .9, "Labels: median end-to-end latency (release + fit + intervals). The full 1000×1000 mass covariance "
                      f"in the rust_sampling.py 'pipeline' scope adds {min(cov):.1f}–{max(cov):.1f} ms and is not shown.",
             fontsize=8.5, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(folder/"throughput_stages.png", dpi=200)
    plt.close(fig)


def backend_figure(data, folder):
    if "rust" not in data["backends"]:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for kind, marker in (("continuous", "o"), ("discrete", "s")):
        for b, color in B_COLORS.items():
            row = sorted(cells(data, data=kind, replicates=b, backend="numpy"), key=lambda c: c["n"])
            rust = {c["n"]: c for c in cells(data, data=kind, replicates=b, backend="rust")}
            nb = [c["n"]*b for c in row]
            rel = [c["stages"]["release"]["median"]/rust[c["n"]]["stages"]["release"]["median"] for c in row]
            e2e = [c["stages"]["end_to_end"]["median"]/rust[c["n"]]["stages"]["end_to_end"]["median"] for c in row]
            face = color if kind == "continuous" else "white"
            axes[0].plot(nb, rel, color=color, marker=marker, markerfacecolor=face, linewidth=1.5 if kind == "continuous"
                         else 1, linestyle="-" if kind == "continuous" else "--")
            axes[1].plot(nb, e2e, color=color, marker=marker, markerfacecolor=face, linewidth=1.5 if kind == "continuous"
                         else 1, linestyle="-" if kind == "continuous" else "--")
    for ax, title in zip(axes, ("Release stage", "End-to-end inference")):
        ax.axhline(1, color=INK_2, linewidth=1)
        ax.set_xscale("log")
        ax.set_ylim(.45, 1.12)
        ax.set_xlabel("Bootstrap draws per release, n·B (log scale)", color=INK_2)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        tidy(ax)
        ax.text(.02, .97, "above 1: Rust faster", fontsize=8, color=INK_2, va="top", transform=ax.transAxes)
        ax.text(.02, .03, "below 1: NumPy faster", fontsize=8, color=INK_2, va="bottom", transform=ax.transAxes)
    axes[0].set_ylabel("Median NumPy time ÷ median Rust time")
    handles = [Line2D([], [], color=B_COLORS[b], linewidth=2, label=f"B={b}") for b in B_COLORS]
    handles += [Line2D([], [], color=INK_2, marker="o", linewidth=1.5, label="continuous (index draws)"),
                Line2D([], [], color=INK_2, marker="s", markerfacecolor="white", linestyle="--", linewidth=1,
                       label="discrete (counts)")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle("NumPy vs Rust sampling backend (same data, interleaved; native arm64)", x=.01, ha="left", fontsize=12)
    fig.text(.01, .91, env_line(data) + f"; Rust extension {data['environment']['rust_extension']}, "
             f"{data['environment']['rustc']}", fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, .08, 1, .9))
    fig.savefig(folder/"throughput_numpy_vs_rust.png", dpi=200)
    plt.close(fig)


def memory_figure(data, folder):
    mem = data["memory"]["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for kind, marker in (("continuous", "o"), ("discrete", "s")):
        for be, (color, _, label) in BACKEND.items():
            row = sorted((c for c in mem if c["data"] == kind and c["backend"] == be), key=lambda c: c["n"]*c["replicates"])
            if not row:
                continue
            nb = [c["n"]*c["replicates"] for c in row]
            face = color if kind == "continuous" else "white"
            style = dict(color=color, marker=marker, markerfacecolor=face, linestyle="none", markersize=6)
            if be == "numpy":
                axes[0].plot(nb, [c["release_traced_peak_bytes"]/2**20 for c in row], **style)
            else:
                axes[0].plot(nb, [c["analytic_sampling_bytes"]/2**20 for c in row], **style)
            axes[1].plot(nb, [c["peak_rss_bytes"]/2**20 for c in row], **style)
    axes[0].axhline(32, color=INK_2, linewidth=1, linestyle="--")
    axes[0].text(2.5e4, 22, "32 MiB default memory_bytes budget", fontsize=8, color=INK_2, va="top")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Peak sampling memory per release (MiB)")
    axes[0].set_title("Principal sampling allocation (NumPy: tracemalloc; Rust: analytic)", fontsize=10, loc="left")
    axes[1].set_ylabel("Peak process RSS (MiB)")
    axes[1].set_title("Whole process (fresh process per configuration)", fontsize=10, loc="left")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Bootstrap draws per release, n·B (log scale)", color=INK_2)
        tidy(ax)
    handles = [matplotlib.patches.Patch(color=c, label=l) for c, _, l in BACKEND.values()]
    handles += [Line2D([], [], color=INK_2, marker="o", linestyle="none", label="continuous"),
                Line2D([], [], color=INK_2, marker="s", markerfacecolor="white", linestyle="none", label="discrete")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Memory: sampling scratch is capped; process RSS is dominated by the interpreter and libraries",
                 x=.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, .08, 1, .95))
    fig.savefig(folder/"throughput_memory.png", dpi=200)
    plt.close(fig)


def parallel_figure(data, folder):
    if "threads" not in data or "processes" not in data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    names = {"release": "release", "fit": "fit", "mass_covariance": "mass covariance"}
    colors = {"release": "#257de0", "fit": "#f47230", "mass_covariance": "#f2a600"}
    workload = data["threads"]["results"][0]["workloads"][1]
    for stage in names:
        xs, ys = [], []
        for r in data["threads"]["results"]:
            w = [w for w in r["workloads"] if (w["data"], w["n"], w["replicates"]) ==
                 (workload["data"], workload["n"], workload["replicates"])][0]
            xs.append(r["requested_threads"])
            ys.append(1e3*w["stages"][stage]["median"])
        ax.plot(xs, ys, color=colors[stage], marker="o", linewidth=2, label=names[stage])
        ax.text(xs[-1]*1.06, ys[-1], names[stage], fontsize=8.5, color=INK, va="center")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8])
    ax.set_xticklabels(["1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlim(.8, 14)
    ax.set_xlabel("BLAS / OpenMP threads", color=INK_2)
    ax.set_ylabel("Median stage time (ms, log scale)")
    ax.set_title(f"Threads: {workload['data']}, n={workload['n']:,}, B={workload['replicates']}", fontsize=10, loc="left")
    tidy(ax)
    ax = axes[1]
    series = {}
    for r in data["processes"]["results"]:
        series.setdefault((r["data"], r["n"], r["replicates"], r["backend"]), []).append(r)
    palette = ["#257de0", "#f47230", "#00b894"]
    for (k, n, b, be), color in zip(series, palette):
        rows = sorted(series[k, n, b, be], key=lambda r: r["processes"])
        p = [r["processes"] for r in rows]
        speed = [r["inferences_per_second"]/rows[0]["inferences_per_second"] for r in rows]
        ax.plot(p, speed, color=color, marker="o", linewidth=2,
                label=f"{be}, n={n:,}, B={b} ({rows[0]['inferences_per_second']:.0f}/s at 1)")
    ax.plot([1, 8], [1, 8], color=INK_2, linewidth=1, linestyle="--", label="ideal")
    ax.set_xticks([1, 2, 4, 8])
    ax.set_xlabel("Concurrent single-threaded worker processes", color=INK_2)
    ax.set_ylabel("Throughput relative to 1 process")
    ax.set_title("Processes: completed inferences per second", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    tidy(ax)
    fig.suptitle("Parallelism: extra BLAS threads do not help; independent processes scale", x=.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(folder/"throughput_parallel.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/throughput_native.json"))
    parser.add_argument("--folder", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    args.folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK_2})
    scaling_figure(data, args.folder)
    stage_figure(data, args.folder)
    backend_figure(data, args.folder)
    memory_figure(data, args.folder)
    parallel_figure(data, args.folder)
    print(f"wrote throughput_*.png to {args.folder}")


if __name__ == "__main__":
    main()
