"""Fast checks for the --mu option of benchmarks/coverage.py (few trials only)."""
import argparse
import math

import numpy as np
import pytest

from benchmarks import coverage


@pytest.mark.parametrize("text", ["0", "-1", "-0.0", "nan", "inf", "-inf", "abc", ""])
def test_mu_rejects_nonpositive_nonfinite_and_non_numeric(text):
    with pytest.raises(argparse.ArgumentTypeError):
        coverage.positive_finite(text)


@pytest.mark.parametrize("text, value", [("1", 1.), ("0.3", .3), ("3e0", 3.), ("1e-3", 1e-3)])
def test_mu_accepts_positive_finite(text, value):
    assert coverage.positive_finite(text) == value


def test_default_mu_is_one_and_matches_explicit_mu():
    default, default_records, _ = coverage.run(trials=3)
    explicit, explicit_records, _ = coverage.run(trials=3, mu=1.)
    assert default == explicit and default["mu"] == 1.
    assert [r["deconvolution"] for r in default_records] == [r["deconvolution"] for r in explicit_records]


def test_noise_sd_follows_reference_convention_and_scales_inversely_with_mu():
    sigmas = {mu: coverage.run(trials=1, mu=mu)[2].sigma for mu in (.3, 1., 3.)}
    for mu, sigma in sigmas.items():
        expected = 1.125*math.sqrt(coverage.REPLICATES)/(coverage.N*mu)
        assert sigma == pytest.approx(expected, rel=1e-12)


def test_run_records_are_finite_and_ordered():
    summary, records, _ = coverage.run(trials=2, mu=.3)
    assert summary["trials"] == 2 and summary["mu"] == .3
    for record in records:
        for key in ("asymptotic", "deconvolution"):
            lower, upper = record[key]
            assert np.isfinite([lower, upper]).all() and lower <= upper
        assert record["release_seconds"] > 0 and record["fit_seconds"] > 0


@pytest.mark.parametrize("text", ["1", "0", "-5", "2.5", "abc", ""])
def test_replicates_rejects_counts_below_two_and_non_integers(text):
    with pytest.raises(argparse.ArgumentTypeError):
        coverage.replicate_count(text)


def test_replicates_accepts_integers_from_two():
    assert coverage.replicate_count("2") == 2 and coverage.replicate_count("1000") == 1000


def test_legacy_datasets_replay_the_original_single_stream():
    datasets = coverage.legacy_datasets(4)
    for mu in (.3, 1.):  # noise scale must not change stream consumption
        _, records, _ = coverage.run(trials=4, mu=mu)
        _, matched, _ = coverage.run(trials=4, mu=mu, datasets=datasets)
        assert [r["data_digest"] for r in records] == [r["data_digest"] for r in matched]


def test_matched_datasets_are_shared_across_replicate_counts_and_deterministic():
    datasets = coverage.legacy_datasets(3)
    digests = {b: [r["data_digest"] for r in coverage.run(trials=3, replicates=b, datasets=datasets)[1]]
               for b in (50, 200, 1000)}
    assert digests[50] == digests[200] == digests[1000]
    first = coverage.run(trials=3, replicates=50, mu=.3, datasets=datasets)
    again = coverage.run(trials=3, replicates=50, mu=.3, datasets=datasets)
    assert first[0] == again[0] and "streams" in first[0]


def test_noise_sd_is_recalibrated_with_sqrt_replicates():
    for b in (50, 200, 1000):
        sigma = coverage.run(trials=1, replicates=b, mu=.3)[2].sigma
        assert sigma == pytest.approx(1.125*math.sqrt(b)/(coverage.N*.3), rel=1e-12)


def test_default_summary_has_no_stream_key():
    assert "streams" not in coverage.run(trials=1)[0]


@pytest.mark.parametrize("text", ["1", "0", "-10", "2.5", "abc"])
def test_sample_size_rejects_values_below_two_and_non_integers(text):
    with pytest.raises(argparse.ArgumentTypeError):
        coverage.sample_size(text)


def test_noise_and_sensitivity_are_recalibrated_with_n():
    for n in (500, 2000, 10000):
        _, records, calibration = coverage.run(trials=1, mu=.3, replicates=50, n=n)
        assert calibration.sigma == pytest.approx(1.125*math.sqrt(50)/(n*.3), rel=1e-12)
        assert calibration.sensitivity == pytest.approx(1/n)


def test_streamed_replay_matches_array_replay_and_default_n():
    array = coverage.legacy_datasets(3)
    streamed = np.array(list(coverage.iter_legacy_datasets(3, coverage.N)))
    np.testing.assert_array_equal(array, streamed)
    small = coverage.legacy_datasets(3, n=500)
    assert small.shape == (3, 500)
    summary, records, _ = coverage.run(trials=3, n=500, datasets=coverage.iter_legacy_datasets(3, 500))
    original, original_records, _ = coverage.run(trials=3, n=500)
    assert [r["data_digest"] for r in records] == [r["data_digest"] for r in original_records]


def test_dataset_size_must_match_n():
    with pytest.raises(ValueError, match="expected"):
        coverage.run(trials=1, n=500, datasets=coverage.legacy_datasets(1))


def test_n_sweep_worker_reports_memory_and_timing():
    from benchmarks import coverage_n_sweep
    cell = coverage_n_sweep.worker(500, 50, 1., 2)
    assert cell["memory"]["peak_rss_bytes"] >= cell["memory"]["baseline_rss_bytes"] > 0
    assert cell["memory"]["traced_peak_per_trial_bytes"] > 0
    assert set(cell["timing"]) == set(coverage_n_sweep.STAGES) and len(cell["rows"]) == 2


def test_validation_configurations_hit_targets_and_share_n_across_arms():
    from benchmarks import coverage_validation as v
    configs = v.configurations()
    assert len(configs) == len(v.DISTRIBUTIONS)*len(v.TARGETS)*len(v.ARMS)
    for c in configs:
        assert abs(c["r"] - c["target_r"]) < 2e-3
    pairs = {}
    for c in configs:
        pairs.setdefault((c["distribution"], c["target_r"]), set()).add(c["n"])
    assert all(len(ns) == 1 for ns in pairs.values())


def test_validation_population_moments():
    from benchmarks import coverage_validation as v
    d = v.DISTRIBUTIONS
    assert d["bernoulli"]["mean"] == .4 and d["bernoulli"]["variance"] == pytest.approx(.24)
    assert d["beta"]["mean"] == pytest.approx(2/7) and d["beta"]["variance"] == pytest.approx(10/392)
    sample = d["beta"]["draw"](np.random.default_rng(1), 400_000)
    assert sample.mean() == pytest.approx(2/7, abs=1e-3) and sample.var() == pytest.approx(10/392, rel=2e-2)


def test_validation_streams_are_deterministic_and_new():
    from benchmarks import coverage_validation as v
    a = list(v.datasets("bernoulli", 50, 2))
    b = list(v.datasets("bernoulli", 50, 2))
    np.testing.assert_array_equal(a[0], b[0])
    assert not np.array_equal(v.trial_streams("beta")(0).random(4), np.random.default_rng([coverage.SEED, 0]).random(4))
    assert not np.array_equal(v.trial_streams("beta")(0).random(4), v.trial_streams("beta")(1).random(4))


def test_validation_rule_scoring():
    from benchmarks import coverage_validation as v
    assert v.predict(1.3) == "near_nominal" and v.predict(1.31) == "overcover"
    make = lambda lo, hi: {"deconvolution": {"coverage_95_percent_interval": [lo, hi]}}
    assert v.classify(make(.88, .92)) == "near_nominal"
    assert v.classify(make(.91, .95)) == "overcover"
    assert v.classify(make(.85, .89)) == "undercover"


def test_run_records_nonprivate_wald_and_scores_against_true_mean():
    from benchmarks import coverage_validation as v
    summary, records, _ = coverage.run(trials=2, mu=1., replicates=50, n=500,
                                       datasets=v.datasets("bernoulli", 500, 2),
                                       trial_rng=v.trial_streams("bernoulli"), true_mean=.4)
    assert summary["streams"].startswith("matched: caller-supplied")
    for r in records:
        lo, hi = r["nonprivate"]
        assert lo < hi and abs((lo+hi)/2 - .4) < .1
    with pytest.raises(ValueError):
        coverage.run(trials=1, trial_rng=v.trial_streams("beta"))


def test_validation_worker_smoke():
    from benchmarks import coverage_validation as v
    cell = v.worker("beta", 600, 50, 1., 2)
    assert cell["summary"]["true_mean"] == pytest.approx(2/7) and cell["summary"]["seed"] == v.SEED
    assert cell["memory"]["traced_peak_per_trial_bytes"] > 0 and len(cell["rows"]) == 2


def test_validation_offset_continues_the_same_trials():
    from benchmarks import coverage_validation as v
    whole = v.worker("bernoulli", 300, 50, .5, 6, seed=20261212)["rows"]
    tail = v.worker("bernoulli", 300, 50, .5, 2, seed=20261212, start=4)
    assert [r[:12] for r in whole[4:]] == [r[:12] for r in tail["rows"]]
    assert tail["summary"]["first_trial"] == 5 and "first_trial" not in v.worker("bernoulli", 300, 50, .5, 2)["summary"]


def test_frozen_rules_are_intact_and_predict_consistently():
    from benchmarks import coverage_rules as cr
    frozen = cr.load_frozen()
    rules = frozen["rules"]
    assert frozen["protocol"]["seed"] not in (coverage.SEED, 20261211)
    for cell in frozen["heldout_design"]:
        assert cell["predictions"] == cr.predictions(rules, cell["r"], cell["replicates"])
        assert cell["r"] == pytest.approx(cr.noise_ratio(cell["n"], cell["replicates"], cell["mu"],
                                                         math.sqrt(__import__("benchmarks.coverage_validation",
                                                                              fromlist=["x"]).DISTRIBUTIONS[
                                                                       cell["distribution"]]["variance"])))
    # f* is where the continuous model's coverage link reaches the 92% tolerance.
    cont = rules["continuous"]
    assert float(cr.coverage_from_f(cont["f_star"], cont["k"])) == pytest.approx(cr.TOLERANCE)
    # Width inflation decreases in B and increases in r for the frozen model.
    f = lambda r, b: float(cr.width_model(cont["params"], r, b))  # noqa: E731
    assert f(1.5, 50) > f(1.5, 200) > f(1.5, 800) and f(1., 200) < f(1.5, 200) < f(2., 200)


def test_frozen_rules_detect_tampering(tmp_path):
    import json
    from benchmarks import coverage_rules as cr
    data = json.loads(cr.FROZEN.read_text())
    data["rules"]["universal"]["threshold"] = 1.4
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        cr.load_frozen(path)


def test_heldout_summary_counts_coverage_and_width():
    from benchmarks import coverage_heldout as h
    cell = dict(distribution="bernoulli", n=400)
    rows = [["bernoulli", 400, 50, 1., 1, .3, .5, .35, .45, .36, .44, 1, 0, 0, 0, 0],
            ["bernoulli", 400, 50, 1., 2, .41, .5, .42, .48, .41, .47, 0, 0, 0, 0, 0]]
    s = h.summarize(cell, rows)
    assert s["deconvolution"]["covered"] == 1 and s["asymptotic"]["covered"] == 1 and s["wald"]["covered"] == 1
    assert s["converged"] == 1 and s["deconvolution"]["mean_width"] == pytest.approx(.08)
    assert s["oracle_width"] == pytest.approx(2*1.6448536*math.sqrt(.24)/20, rel=1e-6)


def test_throughput_inference_stages_are_consistent():
    from benchmarks import throughput as tp
    x = tp.dataset("discrete", 400)
    assert len(np.unique(x)) <= 16 and np.array_equal(x, tp.dataset("discrete", 400))
    out = tp.inference(x, tp.calibration(400, 50), 50, "numpy", seed=1)
    assert set(out) == set(tp.STAGES) and all(v > 0 for v in out.values())
    assert out["end_to_end"] == pytest.approx(out["release"] + out["fit"] + out["deconvolution_interval"]
                                              + out["asymptotic_interval"])
    assert out["reference_pipeline"] == pytest.approx(out["release"] + out["fit"] + out["mass_covariance"])
    d = tp.describe([1., 2., 3., 4.])
    assert d["median"] == 2.5 and d["min"] == 1. and d["samples"] == 4


def test_throughput_analytic_sampling_memory_respects_budget():
    from benchmarks import throughput as tp
    budget = 32*1024**2
    assert tp.analytic_sampling_bytes("continuous", 100000, 1000, "numpy") <= budget
    assert tp.analytic_sampling_bytes("continuous", 500, 50, "numpy") == 16*500*50
    assert tp.analytic_sampling_bytes("continuous", 100000, 1000, "rust") == 8*100000 + 8*1000
