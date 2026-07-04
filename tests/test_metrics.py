"""Unit tests for quality metrics computations."""

import numpy as np
import pytest

from src.metrics import (
    compute_snr,
    compute_rmse,
    compute_detection_metrics,
    compute_latency,
    compute_drift,
)


def test_snr_perfect_filter():
    """A filter that returns the clean signal exactly should yield very high SNR."""
    clean = np.sin(np.linspace(0, 4 * np.pi, 500))
    snr = compute_snr(clean, clean)
    assert snr > 50.0


def test_snr_noisy_filter():
    """Adding substantial noise should produce a meaningfully lower SNR."""
    rng = np.random.default_rng(0)
    clean = np.sin(np.linspace(0, 4 * np.pi, 1000))
    noisy = clean + rng.normal(0, 0.3, len(clean))
    snr_noisy = compute_snr(clean, noisy)
    snr_clean = compute_snr(clean, clean)
    assert snr_noisy < snr_clean
    assert snr_noisy < 15.0


def test_rmse_zero_for_identical():
    signal = np.array([0.1, 0.2, 0.5, 0.8, 0.3])
    assert compute_rmse(signal, signal) == pytest.approx(0.0, abs=1e-9)


def test_rmse_scales_with_error():
    clean = np.ones(100)
    slightly_off = clean + 0.01
    very_off = clean + 0.5
    assert compute_rmse(clean, slightly_off) < compute_rmse(clean, very_off)


def test_detection_metrics_perfect():
    mask = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0])
    p, r, f1, fpr = compute_detection_metrics(mask, mask)
    assert p == pytest.approx(1.0)
    assert r == pytest.approx(1.0)
    assert f1 == pytest.approx(1.0)
    assert fpr == pytest.approx(0.0)


def test_detection_metrics_all_zero_pred():
    truth = np.array([0, 1, 1, 0, 1])
    pred = np.zeros(5, dtype=int)
    p, r, f1, fpr = compute_detection_metrics(truth, pred)
    assert r == pytest.approx(0.0)
    assert p == pytest.approx(0.0)


def test_detection_metrics_all_one_pred():
    truth = np.array([0, 1, 1, 0, 1])
    pred = np.ones(5, dtype=int)
    p, r, f1, fpr = compute_detection_metrics(truth, pred)
    assert r == pytest.approx(1.0)
    assert fpr > 0.0


def test_latency_zero_for_exact_match():
    onsets = [10, 50, 100]
    pred = np.array([10, 50, 100])
    latency = compute_latency(onsets, pred, sample_rate_hz=100.0)
    assert latency == pytest.approx(0.0, abs=1e-6)


def test_latency_increases_with_delay():
    onsets = [10, 100]
    pred_fast = np.array([12, 102])
    pred_slow = np.array([20, 110])
    lat_fast = compute_latency(onsets, pred_fast, sample_rate_hz=100.0)
    lat_slow = compute_latency(onsets, pred_slow, sample_rate_hz=100.0)
    assert lat_fast < lat_slow


def test_drift_zero_for_identical():
    signal = np.sin(np.linspace(0, 2 * np.pi, 300))
    drift = compute_drift(signal, signal, sample_rate_hz=100.0)
    assert drift == pytest.approx(0.0, abs=1e-9)


def test_drift_positive_for_diverging():
    t = np.arange(1000)
    clean = np.sin(t * 0.1)
    # add a linear trend: 0.001 signal units per sample = 0.1 units/second = 6 units/min
    drifted = clean + 0.001 * t
    drift = compute_drift(drifted, clean, sample_rate_hz=100.0)
    assert drift > 0.0
    # normalized drift should be in the right ballpark
    signal_rms = float(np.sqrt(np.mean(clean ** 2)))
    expected_slope_per_min = 0.001 * 100 * 60  # units per minute
    expected_normalized = expected_slope_per_min / signal_rms
    assert abs(drift - expected_normalized) / expected_normalized < 0.05


def test_end_to_end_pipeline():
    """Smoke test: full pipeline produces valid QualityMetrics for all algorithms."""
    from src.data_generator import generate_sensor_stream
    from src.algorithms import ALL_ALGORITHMS
    from src.metrics import evaluate

    stream = generate_sensor_stream(duration_s=5.0, sample_rate_hz=100.0, seed=0)
    for algo in ALL_ALGORITHMS:
        output = algo.process(stream.signal, stream.sample_rate_hz)
        metrics = evaluate(stream, output)
        assert metrics.snr_db > -100
        assert 0.0 <= metrics.precision <= 1.0
        assert 0.0 <= metrics.recall <= 1.0
        assert metrics.latency_ms >= 0.0
        assert metrics.drift_per_minute >= 0.0
