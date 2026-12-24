"""Dedicated throughput, scalability and memory benchmark for the mean pipeline (Phase 7).

Run from the repository root (each pass writes into one JSON file):
    python -m benchmarks.throughput --output benchmarks/throughput_native.json
    python -m benchmarks.throughput --passes timing memory --backends numpy \
        --output benchmarks/throughput_rosetta.json        # e.g. under the x86-64 Anaconda Python

Workloads (public synthetic data, generated once per (data, n) with seed 2026):
  continuous: clip(N(.5, 1), 0, 1) - mostly unique values, so method="auto" uses
              the tiled index-draw sampler;
  discrete:   16 equally spaced values in [0, 1] - repeated values, so "auto" uses
              the exact multinomial counts sampler (as in benchmarks/scaling.py and
              benchmarks/rust_sampling.py).
  n in {500, 2000, 10000, 50000, 100000}; B in {50, 200, 500, 1000}; mu = 1
  (paper asymptotic calibration). mu only changes the noise sd; the timing pass
  checks its effect on fit time separately ("mu_check").

Stages per inference (perf_counter_ns, one BLAS/OpenMP thread unless stated):
  release                bootstrap_mean: validation, clipping, unique/aggregation,
                         sampling, Gaussian noise (same scope as rust_sampling.py)
  fit                    deconvolve (reference model, pointwise statistics)
  deconvolution_interval fit.interval(alpha=.1)
  asymptotic_interval    asymptotic_interval(release, .1)
  mass_covariance        full 1000 x 1000 mass covariance (lazy property)
  end_to_end             release + fit + both intervals (the coverage benchmarks' scope)
  reference_pipeline     release + fit + mass covariance (rust_sampling.py / RUST_RESULTS
                         "pipeline" scope; it excludes interval extraction)
Excluded everywhere: imports/startup, data generation, calibration, file I/O.

Passes:
  timing     one untimed warm-up round, then --repeats rounds; each round runs every
             (data, n, B) once per backend; configuration order is rotated each round
             and backend order alternates, to spread drift and order effects.
  memory     a fresh subprocess per (data, n, B, backend): peak RSS (ru_maxrss) after
             3 inferences, its high-water increase over the post-import/post-data
             baseline, and the tracemalloc peak of one release (NumPy-allocated memory:
             the principal sampling scratch). Rust's own heap is invisible to
             tracemalloc; its sampling memory is reported analytically (8n input copy,
             8B output).
  threads    subprocesses with 1, 2, 4, 8 BLAS threads on representative workloads.
  processes  1, 2, 4, 8 concurrent single-threaded worker processes; completed
             inferences per second across processes (the scaling relevant to trials).
These are measurements of this machine; they are not comparisons with the authors'
R implementation (see RUST_RESULTS.md for the only matched R comparison).
"""
import os
import sys

if "--threads-worker" not in sys.argv:  # pin BLAS/OpenMP before NumPy loads (thread pass sets its own)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"

import argparse  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import gc  # noqa: E402
from importlib.metadata import PackageNotFoundError, version  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
from pathlib import Path  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import tracemalloc  # noqa: E402

import numpy as np  # noqa: E402

from dp_boot import asymptotic_calibration, asymptotic_interval, bootstrap_mean, deconvolve  # noqa: E402

ALPHA = .1
SIZES = (500, 2000, 10000, 50000, 100000)
REPLICATES = (50, 200, 500, 1000)
DATA = ("continuous", "discrete")
MU = 1.
STAGES = ("release", "fit", "deconvolution_interval", "asymptotic_interval", "mass_covariance",
          "end_to_end", "reference_pipeline")
THREAD_COUNTS = (1, 2, 4, 8)
THREAD_WORKLOADS = (("continuous", 10000, 200), ("continuous", 100000, 1000), ("discrete", 100000, 1000))
PROCESS_COUNTS = (1, 2, 4, 8)
PROCESS_WORKLOADS = (("continuous", 10000, 200, "numpy", 200), ("continuous", 100000, 1000, "numpy", 12),
                     ("continuous", 100000, 1000, "rust", 12))
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS")


def _repo_relative(path):
    """Record an interpreter path relative to the repository so results carry no home directory."""
    root = Path(__file__).resolve().parents[1]
    try:
        return str(Path(path).absolute().relative_to(root))
    except ValueError:
        return Path(path).name


def dataset(kind, n):
    rng = np.random.default_rng([2026, n, DATA.index(kind)])
    if kind == "continuous":
        return np.clip(rng.normal(.5, 1., n), 0, 1)
    return rng.integers(0, 16, n) / 15


def calibration(n, b, mu=MU):
    return asymptotic_calibration(1/n, b, mu*np.sqrt(2-2/np.e)/1.125)


def rust_available():
    try:
        import dp_boot_native  # noqa: F401
        return True
    except ImportError:
        return False


def inference(x, cal, b, backend, seed):
    """One inference; returns stage durations in seconds."""
    t0 = time.perf_counter_ns()
    release = bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=cal, rng=seed, backend=backend)
    t1 = time.perf_counter_ns()
    fit = deconvolve(release)
    t2 = time.perf_counter_ns()
    fit.interval(ALPHA)
    t3 = time.perf_counter_ns()
    asymptotic_interval(release, ALPHA)
    t4 = time.perf_counter_ns()
    _ = fit.mass_covariance
    t5 = time.perf_counter_ns()
    if not fit.converged:
        raise RuntimeError(f"fit did not converge (n={len(x)}, B={b}, backend={backend}, seed={seed})")
    s = 1e-9
    return dict(release=(t1-t0)*s, fit=(t2-t1)*s, deconvolution_interval=(t3-t2)*s,
                asymptotic_interval=(t4-t3)*s, mass_covariance=(t5-t4)*s, end_to_end=(t4-t0)*s,
                reference_pipeline=((t2-t0)+(t5-t4))*s)


def describe(samples):
    a = np.asarray(samples)
    return dict(median=float(np.median(a)), p90=float(np.quantile(a, .9)), p95=float(np.quantile(a, .95)),
                mean=float(a.mean()), min=float(a.min()), samples=len(a))


def max_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value*1024)


def sysctl(name):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    import scipy
    try:
        from threadpoolctl import threadpool_info
        pools = [{k: p.get(k) for k in ("user_api", "internal_api", "version", "num_threads", "architecture")}
                 for p in threadpool_info()]
    except ImportError:
        pools = "threadpoolctl not installed"
    rustc = None
    tools = Path(".tools")
    if (tools/"cargo/bin/rustc").exists():
        env = dict(os.environ, RUSTUP_HOME=str((tools/"rustup").resolve()), CARGO_HOME=str((tools/"cargo").resolve()))
        rustc = subprocess.run([str(tools/"cargo/bin/rustc"), "-V"], capture_output=True, text=True, env=env).stdout.strip()
    try:
        native = version("fast-dp-boot-native")
    except PackageNotFoundError:
        native = None
    return dict(cpu=sysctl("machdep.cpu.brand_string") or platform.processor(), machine=platform.machine(),
                rosetta_translated=sysctl("sysctl.proc_translated") == "1",
                performance_cores=sysctl("hw.perflevel0.physicalcpu"), efficiency_cores=sysctl("hw.perflevel1.physicalcpu"),
                logical_cpus=os.cpu_count(), memory_bytes=int(sysctl("hw.memsize") or 0),
                os=f"macOS {platform.mac_ver()[0]}" if sys.platform == "darwin" else platform.platform(),
                python=platform.python_version(), python_implementation=platform.python_implementation(),
                python_executable=_repo_relative(sys.executable), numpy=np.__version__, scipy=scipy.__version__, blas=pools,
                thread_environment={k: os.environ.get(k) for k in THREAD_VARIABLES},
                rust_extension=native, rustc=rustc)


def timing_pass(backends, repeats, sizes=SIZES, replicates=REPLICATES):
    configs = [(d, n, b) for d in DATA for n in sizes for b in replicates]
    data = {(d, n): dataset(d, n) for d in DATA for n in sizes}
    cals = {(n, b): calibration(n, b) for n in sizes for b in replicates}
    samples = {(c, be): {s: [] for s in STAGES} for c in configs for be in backends}
    for round_ in range(-1, repeats):  # round -1 is the untimed warm-up
        shift = max(round_, 0) % len(configs)
        for j, (d, n, b) in enumerate(configs[shift:]+configs[:shift]):
            order = backends if (round_+j) % 2 == 0 else backends[::-1]
            for be in order:
                out = inference(data[d, n], cals[n, b], b, be, seed=10_000*(round_+2)+j)
                if round_ >= 0:
                    for s in STAGES:
                        samples[(d, n, b), be][s].append(out[s])
        if round_ >= 0 and (round_+1) % 10 == 0:
            print(f"timing round {round_+1}/{repeats}", flush=True)
    cells = []
    for (d, n, b), be in samples:
        st = {s: describe(v) for s, v in samples[(d, n, b), be].items()}
        cells.append(dict(data=d, n=n, replicates=b, backend=be, stages=st,
                          inferences_per_second=1/st["end_to_end"]["median"],
                          release_share_of_end_to_end=st["release"]["median"]/st["end_to_end"]["median"]))
    # mu only changes the noise sd; check whether that moves fit time.
    mu_check = []
    for d, n, b in (("continuous", 10000, 200), ("continuous", 100000, 1000)):
        for mu in (.3, 1., 3.):
            cal = calibration(n, b, mu)
            x = data[d, n] if (d, n) in data else dataset(d, n)
            runs = [inference(x, cal, b, "numpy", seed=7_000+i) for i in range(3+repeats//2)][3:]
            mu_check.append(dict(data=d, n=n, replicates=b, mu=mu,
                                 fit=describe([r["fit"] for r in runs]), release=describe([r["release"] for r in runs])))
    return dict(repeats=repeats, cells=cells, mu_check=mu_check)


def memory_worker(kind, n, b, backend):
    if backend == "rust":
        import dp_boot_native  # noqa: F401  (load the extension before the baseline)
    x = dataset(kind, n)
    cal = calibration(n, b)
    small = dataset(kind, 64)
    inference(small, calibration(64, b), b, backend, seed=0)  # warm code paths at negligible size
    gc.collect()
    baseline = max_rss_bytes()
    release = bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=cal, rng=1, backend=backend)
    after_release = max_rss_bytes()
    for i in range(3):
        inference(x, cal, b, backend, seed=2+i)
    peak = max_rss_bytes()
    del release
    gc.collect()
    tracemalloc.start()
    bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=cal, rng=9, backend=backend)
    release_traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.reset_peak()
    release = bootstrap_mean(x, bounds=(0, 1), replicates=b, calibration=cal, rng=10, backend=backend)
    tracemalloc.reset_peak()
    fit = deconvolve(release)
    fit.interval(ALPHA)
    asymptotic_interval(release, ALPHA)
    _ = fit.mass_covariance
    inference_traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return dict(baseline_rss_bytes=baseline, release_rss_increase_bytes=after_release-baseline,
                peak_rss_bytes=peak, peak_rss_increase_bytes=peak-baseline,
                release_traced_peak_bytes=int(release_traced),
                fit_intervals_covariance_traced_peak_bytes=int(inference_traced))


def analytic_sampling_bytes(kind, n, b, backend, budget=32*1024**2):
    if backend == "rust":
        return 8*n + 8*b + (16*16 if kind == "discrete" else 0)
    if kind == "discrete":   # multinomial weights batch: 8 bytes per (replicate, value), plus products
        return min(budget, 16*16*b)
    capacity = max(1, budget//16)
    batch = max(1, min(b, capacity//n))
    tile = max(1, min(n, capacity//batch))
    return 16*batch*tile


def child(flag, payload, env=None):
    out = subprocess.run([sys.executable, "-m", "benchmarks.throughput", flag, json.dumps(payload)],
                         capture_output=True, text=True, env=env)
    if out.returncode:
        raise RuntimeError(out.stderr.strip().splitlines()[-1] if out.stderr.strip() else f"exit {out.returncode}")
    return json.loads(out.stdout)


def memory_pass(backends, sizes=SIZES, replicates=REPLICATES):
    cells = []
    for d in DATA:
        for n in sizes:
            for b in replicates:
                for be in backends:
                    m = child("--memory-worker", dict(data=d, n=n, replicates=b, backend=be))
                    cells.append(dict(data=d, n=n, replicates=b, backend=be, **m,
                                      analytic_sampling_bytes=analytic_sampling_bytes(d, n, b, be)))
        print(f"memory pass: {d} done", flush=True)
    return dict(cells=cells)


def threads_worker(repeats):
    from threadpoolctl import threadpool_info
    threads = sorted({p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"})
    out = []
    for d, n, b in THREAD_WORKLOADS:
        x, cal = dataset(d, n), calibration(n, b)
        runs = [inference(x, cal, b, "numpy", seed=i) for i in range(3+repeats)][3:]
        out.append(dict(data=d, n=n, replicates=b, stages={s: describe([r[s] for r in runs]) for s in STAGES}))
    return dict(blas_threads=threads, workloads=out)


def threads_pass(repeats):
    results = []
    for k in THREAD_COUNTS:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **{v: str(k) for v in THREAD_VARIABLES})
        r = child("--threads-worker", dict(repeats=repeats), env=env)
        results.append(dict(requested_threads=k, **r))
        print(f"threads pass: {k} done", flush=True)
    return dict(repeats=repeats, results=results)


def process_worker(kind, n, b, backend, runs, start_at):
    x, cal = dataset(kind, n), calibration(n, b)
    for i in range(2):
        inference(x, cal, b, backend, seed=i)
    while time.time() < start_at:
        time.sleep(.001)
    begin = time.time()
    for i in range(runs):
        inference(x, cal, b, backend, seed=100+i)
    return dict(begin=begin, end=time.time(), runs=runs)


def processes_pass(backends):
    results = []
    for d, n, b, be, runs in PROCESS_WORKLOADS:
        if be not in backends:
            continue
        for p in PROCESS_COUNTS:
            start_at = time.time() + 3 + .3*p
            payload = json.dumps(dict(data=d, n=n, replicates=b, backend=be, runs=runs, start_at=start_at))
            procs = [subprocess.Popen([sys.executable, "-m", "benchmarks.throughput", "--process-worker", payload],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(p)]
            outs = []
            for proc in procs:
                stdout, stderr = proc.communicate()
                if proc.returncode:
                    raise RuntimeError(stderr.strip().splitlines()[-1])
                outs.append(json.loads(stdout))
            wall = max(o["end"] for o in outs) - min(o["begin"] for o in outs)
            total = sum(o["runs"] for o in outs)
            per_worker = [o["runs"]/(o["end"]-o["begin"]) for o in outs]
            results.append(dict(data=d, n=n, replicates=b, backend=be, processes=p, runs_per_process=runs,
                                wall_seconds=wall, inferences_per_second=total/wall,
                                per_process_inferences_per_second=dict(min=min(per_worker), max=max(per_worker))))
            print(f"processes pass: {d} n={n} B={b} {be} p={p}: {total/wall:.1f}/s", flush=True)
    return dict(results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--passes", nargs="+", choices=("timing", "memory", "threads", "processes"),
                        default=["timing", "memory", "threads", "processes"])
    parser.add_argument("--backends", nargs="+", choices=("numpy", "rust"))
    parser.add_argument("--repeats", type=int, default=60)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--replicates", type=int, nargs="+", default=list(REPLICATES))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/throughput_native.json"))
    parser.add_argument("--memory-worker", help=argparse.SUPPRESS)
    parser.add_argument("--threads-worker", help=argparse.SUPPRESS)
    parser.add_argument("--process-worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.memory_worker:
        c = json.loads(args.memory_worker)
        print(json.dumps(memory_worker(c["data"], c["n"], c["replicates"], c["backend"])))
        return
    if args.threads_worker:
        print(json.dumps(threads_worker(json.loads(args.threads_worker)["repeats"])))
        return
    if args.process_worker:
        c = json.loads(args.process_worker)
        print(json.dumps(process_worker(c["data"], c["n"], c["replicates"], c["backend"], c["runs"], c["start_at"])))
        return
    if args.repeats < 5:
        parser.error("--repeats must be at least 5")
    backends = tuple(args.backends or (("numpy", "rust") if rust_available() else ("numpy",)))
    if "rust" in backends and not rust_available():
        parser.error("backend 'rust' requested but the native extension is not installed (pip install ./rust)")
    started = time.perf_counter()
    result = dict(measured_at_utc=datetime.now(timezone.utc).isoformat(), environment=environment(),
                  backends=list(backends), mu=MU, alpha=ALPHA, memory_budget_bytes=32*1024**2,
                  stage_scope={"release": "bootstrap_mean incl. validation, clipping, aggregation, sampling, noise",
                               "fit": "deconvolve (reference model, pointwise statistics)",
                               "deconvolution_interval": "fit.interval(.1)",
                               "asymptotic_interval": "asymptotic_interval(release, .1)",
                               "mass_covariance": "full 1000x1000 mass covariance",
                               "end_to_end": "release + fit + both intervals",
                               "reference_pipeline": "release + fit + mass covariance (rust_sampling.py scope)"},
                  notes="Single machine; synthetic public data; paper asymptotic calibration. Not a comparison "
                        "with the authors' R implementation.")
    if "timing" in args.passes:
        result["timing"] = timing_pass(backends, args.repeats, tuple(args.sizes), tuple(args.replicates))
    if "memory" in args.passes:
        result["memory"] = memory_pass(backends, tuple(args.sizes), tuple(args.replicates))
    if "threads" in args.passes:
        result["threads"] = threads_pass(max(args.repeats//2, 10))
    if "processes" in args.passes:
        result["processes"] = processes_pass(backends)
    result["wall_seconds"] = time.perf_counter()-started
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output} ({result['wall_seconds']:.0f} s)")


if __name__ == "__main__":
    main()
