"""Integration and unit tests for the evaluator pipeline."""

import pytest
import yaml

from src.evaluator import (
    GateResult,
    AlgorithmReport,
    EvaluationReport,
    load_config,
    check_gates,
    run_evaluation,
    _build_summary_table,
)
from src.metrics import QualityMetrics


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def minimal_config(tmp_path):
    """Single-scenario, 5-second config for fast integration tests."""
    cfg = {
        "quality_gates": {
            "snr_db": {"min": 5.0, "description": "SNR floor"},
            "rmse": {"max": 0.60, "description": "RMSE ceiling"},
            "precision": {"min": 0.75, "description": "precision floor"},
            "recall": {"min": 0.75, "description": "recall floor"},
            "latency_ms": {"max": 200.0, "description": "latency ceiling"},
            "drift_per_minute": {"max": 0.50, "description": "drift ceiling"},
        },
        "scenarios": [
            {"name": "clean", "noise_std": 0.02, "drift_rate": 0.0, "spike_probability": 0.0},
        ],
        "sampling_rate_hz": 100,
        "signal_duration_s": 5,
    }
    path = tmp_path / "test_config.yaml"
    path.write_text(yaml.dump(cfg))
    return str(path)


@pytest.fixture
def gates_dict():
    return {
        "snr_db": {"min": 5.0},
        "rmse": {"max": 0.60},
        "precision": {"min": 0.75},
        "recall": {"min": 0.75},
        "latency_ms": {"max": 200.0},
        "drift_per_minute": {"max": 0.50},
    }


def _make_metrics(snr=15.0, rmse=0.10, precision=0.90, recall=0.85,
                  f1=0.875, latency_ms=50.0, drift=0.10) -> QualityMetrics:
    return QualityMetrics(
        algorithm="TestAlgo", scenario="test",
        snr_db=snr, rmse=rmse, precision=precision, recall=recall,
        f1=f1, false_positive_rate=0.05,
        latency_ms=latency_ms, drift_per_minute=drift,
    )


# ---------------------------------------------------------------------------
# load_config tests
# ---------------------------------------------------------------------------

def test_load_config_returns_dict(minimal_config):
    assert isinstance(load_config(minimal_config), dict)


def test_load_config_has_required_keys(minimal_config):
    cfg = load_config(minimal_config)
    for key in ("quality_gates", "scenarios", "sampling_rate_hz", "signal_duration_s"):
        assert key in cfg


def test_load_config_quality_gates_complete(minimal_config):
    gates = load_config(minimal_config)["quality_gates"]
    for name in ("snr_db", "rmse", "precision", "recall", "latency_ms", "drift_per_minute"):
        assert name in gates


# ---------------------------------------------------------------------------
# check_gates tests
# ---------------------------------------------------------------------------

def test_check_gates_returns_six_results(gates_dict):
    results = check_gates(_make_metrics(), gates_dict)
    assert len(results) == 6


def test_check_gates_all_pass(gates_dict):
    results = check_gates(_make_metrics(), gates_dict)
    assert all(r.passed for r in results)


def test_check_gates_all_fail(gates_dict):
    bad = _make_metrics(snr=2.0, rmse=0.90, precision=0.50, recall=0.40,
                        f1=0.44, latency_ms=350.0, drift=1.50)
    results = check_gates(bad, gates_dict)
    assert all(not r.passed for r in results)


def test_check_gates_min_gate_direction(gates_dict):
    results = check_gates(_make_metrics(), gates_dict)
    min_metrics = {r.metric for r in results if r.direction == ">="}
    assert min_metrics == {"snr_db", "precision", "recall"}


def test_check_gates_max_gate_direction(gates_dict):
    results = check_gates(_make_metrics(), gates_dict)
    max_metrics = {r.metric for r in results if r.direction == "<="}
    assert max_metrics == {"rmse", "latency_ms", "drift_per_minute"}


def test_check_gates_boundary_min_passes(gates_dict):
    """Exact threshold value on a min gate must pass."""
    metrics = _make_metrics(snr=5.0)  # exactly at min threshold
    results = check_gates(metrics, gates_dict)
    snr_result = next(r for r in results if r.metric == "snr_db")
    assert snr_result.passed


def test_check_gates_boundary_max_passes(gates_dict):
    """Exact threshold value on a max gate must pass."""
    metrics = _make_metrics(rmse=0.60)  # exactly at max threshold
    results = check_gates(metrics, gates_dict)
    rmse_result = next(r for r in results if r.metric == "rmse")
    assert rmse_result.passed


def test_check_gates_result_fields(gates_dict):
    results = check_gates(_make_metrics(), gates_dict)
    for r in results:
        assert isinstance(r, GateResult)
        assert r.metric in ("snr_db", "rmse", "precision", "recall", "latency_ms", "drift_per_minute")
        assert isinstance(r.value, float)
        assert isinstance(r.threshold, float)
        assert isinstance(r.passed, bool)
        assert r.direction in (">=", "<=")


def test_check_gates_partial_pass(gates_dict):
    """Only recall fails → one failure, five passes."""
    metrics = _make_metrics(recall=0.50)
    results = check_gates(metrics, gates_dict)
    failures = [r for r in results if not r.passed]
    assert len(failures) == 1
    assert failures[0].metric == "recall"


# ---------------------------------------------------------------------------
# run_evaluation integration tests (fast: 1 scenario, 5 s)
# ---------------------------------------------------------------------------

def test_run_evaluation_returns_report(minimal_config):
    report = run_evaluation(config_path=minimal_config)
    assert isinstance(report, EvaluationReport)


def test_run_evaluation_report_count(minimal_config):
    """1 scenario × 4 algorithms = 4 AlgorithmReport objects."""
    report = run_evaluation(config_path=minimal_config)
    assert len(report.algorithm_reports) == 4


def test_run_evaluation_scenario_names(minimal_config):
    report = run_evaluation(config_path=minimal_config)
    assert report.scenario_names == ["clean"]


def test_run_evaluation_four_algorithm_names(minimal_config):
    report = run_evaluation(config_path=minimal_config)
    assert len(report.algorithm_names) == 4
    assert len(set(report.algorithm_names)) == 4  # all distinct


def test_run_evaluation_derived_specs_present(minimal_config):
    report = run_evaluation(config_path=minimal_config)
    assert isinstance(report.derived_specs, dict)
    for key in ("event_amplitude", "implied_latency_budget_ms", "implied_snr_floor_db"):
        assert key in report.derived_specs


def test_run_evaluation_reports_have_valid_metrics(minimal_config):
    report = run_evaluation(config_path=minimal_config)
    for r in report.algorithm_reports:
        assert isinstance(r.metrics, QualityMetrics)
        assert r.metrics.snr_db > -100
        assert 0.0 <= r.metrics.precision <= 1.0
        assert 0.0 <= r.metrics.recall <= 1.0
        assert r.metrics.latency_ms >= 0.0


def test_run_evaluation_six_gate_results_per_report(minimal_config):
    report = run_evaluation(config_path=minimal_config)
    for r in report.algorithm_reports:
        assert len(r.gate_results) == 6


# ---------------------------------------------------------------------------
# _build_summary_table tests (via run_evaluation)
# ---------------------------------------------------------------------------

def test_summary_table_has_one_row_per_algorithm(minimal_config):
    report = run_evaluation(config_path=minimal_config)
    assert len(report.summary_table) == 4


def test_summary_table_sorted_by_f1_descending(minimal_config):
    report = run_evaluation(config_path=minimal_config)
    f1_scores = [row["avg_f1"] for row in report.summary_table]
    assert f1_scores == sorted(f1_scores, reverse=True)


def test_summary_table_row_has_all_keys(minimal_config):
    report = run_evaluation(config_path=minimal_config)
    required = {
        "algorithm", "avg_snr_db", "avg_rmse", "avg_precision", "avg_recall",
        "avg_f1", "avg_latency_ms", "avg_drift", "scenarios_passed", "total_scenarios",
    }
    for row in report.summary_table:
        assert required.issubset(set(row.keys()))


def test_summary_table_total_scenarios(minimal_config):
    """Single-scenario config → each row reports total_scenarios = 1."""
    report = run_evaluation(config_path=minimal_config)
    for row in report.summary_table:
        assert row["total_scenarios"] == 1
