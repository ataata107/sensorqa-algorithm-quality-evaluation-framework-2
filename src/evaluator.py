"""Orchestrates end-to-end algorithm quality evaluation across test scenarios."""

from dataclasses import dataclass, field
import yaml
import numpy as np

from src.data_generator import generate_sensor_stream, derive_quality_specs_from_behavior
from src.algorithms import ALL_ALGORITHMS, SensorAlgorithm
from src.metrics import QualityMetrics, evaluate


@dataclass
class GateResult:
    metric: str
    value: float
    threshold: float
    passed: bool
    description: str
    direction: str  # ">=" for min gates, "<=" for max gates


@dataclass
class AlgorithmReport:
    algorithm_name: str
    scenario: str
    metrics: QualityMetrics
    gate_results: list[GateResult] = field(default_factory=list)
    overall_pass: bool = False


@dataclass
class EvaluationReport:
    algorithm_reports: list[AlgorithmReport]
    derived_specs: dict
    scenario_names: list[str]
    algorithm_names: list[str]
    summary_table: list[dict]


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def check_gates(metrics: QualityMetrics, gates: dict) -> list[GateResult]:
    results = []

    def _check(metric, value, gate):
        if "min" in gate:
            passed = value >= gate["min"]
            threshold = gate["min"]
            direction = ">="
        else:
            passed = value <= gate["max"]
            threshold = gate["max"]
            direction = "<="
        return GateResult(
            metric=metric,
            value=value,
            threshold=threshold,
            passed=passed,
            description=gate.get("description", ""),
            direction=direction,
        )

    results.append(_check("snr_db", metrics.snr_db, gates["snr_db"]))
    results.append(_check("rmse", metrics.rmse, gates["rmse"]))
    results.append(_check("precision", metrics.precision, gates["precision"]))
    results.append(_check("recall", metrics.recall, gates["recall"]))
    results.append(_check("latency_ms", metrics.latency_ms, gates["latency_ms"]))
    results.append(_check("drift_per_minute", metrics.drift_per_minute, gates["drift_per_minute"]))

    return results


def run_evaluation(config_path: str = "config/thresholds.yaml") -> EvaluationReport:
    """
    Full evaluation pipeline:
    1. Generate sensor streams for each test scenario
    2. Run each algorithm on each stream
    3. Compute quality metrics and check against gates
    4. Derive behavioral quality specs from the data
    5. Return structured report
    """
    cfg = load_config(config_path)
    gates = cfg["quality_gates"]
    scenarios = cfg["scenarios"]
    sample_rate = cfg["sampling_rate_hz"]
    duration = cfg["signal_duration_s"]

    streams = []
    for i, scenario in enumerate(scenarios):
        stream = generate_sensor_stream(
            duration_s=duration,
            sample_rate_hz=sample_rate,
            noise_std=scenario["noise_std"],
            drift_rate=scenario["drift_rate"],
            spike_probability=scenario["spike_probability"],
            scenario_name=scenario["name"],
            seed=42 + i,
        )
        streams.append(stream)

    derived_specs = derive_quality_specs_from_behavior(streams)

    all_reports: list[AlgorithmReport] = []

    for algo in ALL_ALGORITHMS:
        for stream in streams:
            output = algo.process(stream.signal, stream.sample_rate_hz)
            metrics = evaluate(stream, output)
            gate_results = check_gates(metrics, gates)
            overall_pass = all(g.passed for g in gate_results)
            all_reports.append(AlgorithmReport(
                algorithm_name=algo.name,
                scenario=stream.scenario_name,
                metrics=metrics,
                gate_results=gate_results,
                overall_pass=overall_pass,
            ))

    summary_table = _build_summary_table(all_reports)

    return EvaluationReport(
        algorithm_reports=all_reports,
        derived_specs=derived_specs,
        scenario_names=[s["name"] for s in scenarios],
        algorithm_names=[a.name for a in ALL_ALGORITHMS],
        summary_table=summary_table,
    )


def _build_summary_table(reports: list[AlgorithmReport]) -> list[dict]:
    """Aggregates per-scenario results into an algorithm-level quality summary."""
    from collections import defaultdict
    agg: dict[str, list] = defaultdict(list)

    for r in reports:
        agg[r.algorithm_name].append(r)

    rows = []
    for algo_name, algo_reports in agg.items():
        metrics_list = [r.metrics for r in algo_reports]
        rows.append({
            "algorithm": algo_name,
            "avg_snr_db": round(float(np.mean([m.snr_db for m in metrics_list])), 2),
            "avg_rmse": round(float(np.mean([m.rmse for m in metrics_list])), 4),
            "avg_precision": round(float(np.mean([m.precision for m in metrics_list])), 3),
            "avg_recall": round(float(np.mean([m.recall for m in metrics_list])), 3),
            "avg_f1": round(float(np.mean([m.f1 for m in metrics_list])), 3),
            "avg_latency_ms": round(float(np.mean([m.latency_ms for m in metrics_list])), 1),
            "avg_drift": round(float(np.mean([m.drift_per_minute for m in metrics_list])), 5),
            "scenarios_passed": sum(1 for r in algo_reports if r.overall_pass),
            "total_scenarios": len(algo_reports),
        })

    rows.sort(key=lambda x: x["avg_f1"], reverse=True)
    return rows
