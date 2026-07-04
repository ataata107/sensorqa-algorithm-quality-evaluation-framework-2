"""Unit tests for signal processing algorithms."""

import numpy as np
import pytest

from src.algorithms import (
    SimpleMovingAverage,
    ExponentialMovingAverage,
    KalmanFilter,
    AdaptiveZScoreDetector,
    AlgorithmOutput,
    ALL_ALGORITHMS,
    _mask_to_onsets,
    _enforce_min_duration,
)


SAMPLE_RATE = 100.0
SIGNAL_LENGTH = 1000


def flat_noisy_signal(noise_std: float = 0.05, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0, noise_std, SIGNAL_LENGTH)


def signal_with_event(onset: int = 300, duration: int = 50, amplitude: float = 0.8) -> np.ndarray:
    signal = flat_noisy_signal(noise_std=0.02)
    signal[onset:onset + duration] += amplitude
    return signal


# --- AlgorithmOutput contract ---

def test_all_algorithms_return_correct_output_type():
    signal = flat_noisy_signal()
    for algo in ALL_ALGORITHMS:
        out = algo.process(signal, SAMPLE_RATE)
        assert isinstance(out, AlgorithmOutput)
        assert out.name == algo.name


def test_all_algorithms_filtered_shape_matches_input():
    signal = flat_noisy_signal()
    for algo in ALL_ALGORITHMS:
        out = algo.process(signal, SAMPLE_RATE)
        assert out.filtered_signal.shape == signal.shape
        assert out.detection_mask.shape == signal.shape


def test_all_algorithms_detection_mask_is_binary():
    signal = flat_noisy_signal()
    for algo in ALL_ALGORITHMS:
        out = algo.process(signal, SAMPLE_RATE)
        unique = set(np.unique(out.detection_mask))
        assert unique.issubset({0, 1}), f"{algo.name} mask has non-binary values: {unique}"


def test_all_algorithms_onsets_within_signal_bounds():
    signal = flat_noisy_signal()
    for algo in ALL_ALGORITHMS:
        out = algo.process(signal, SAMPLE_RATE)
        if len(out.event_detections) > 0:
            assert out.event_detections.min() >= 0
            assert out.event_detections.max() < len(signal)


# --- SMA ---

def test_sma_smooths_noisy_signal():
    rng = np.random.default_rng(1)
    signal = rng.normal(0, 0.5, SIGNAL_LENGTH)
    sma = SimpleMovingAverage(window_ms=100.0, threshold=99.0)  # high threshold: no detection
    out = sma.process(signal, SAMPLE_RATE)
    assert out.filtered_signal.var() < signal.var()


def test_sma_detects_clear_event():
    signal = signal_with_event(onset=300, duration=80, amplitude=1.0)
    sma = SimpleMovingAverage(window_ms=50.0, threshold=0.3)
    out = sma.process(signal, SAMPLE_RATE)
    assert out.detection_mask[320:380].sum() > 0, "SMA should detect the event region"


def test_sma_name_includes_window():
    sma = SimpleMovingAverage(window_ms=75.0)
    assert "75" in sma.name


# --- EMA ---

def test_ema_filtered_is_smoother_than_input():
    rng = np.random.default_rng(2)
    signal = np.sin(np.linspace(0, 4 * np.pi, SIGNAL_LENGTH)) + rng.normal(0, 0.3, SIGNAL_LENGTH)
    ema = ExponentialMovingAverage(alpha=0.15, threshold_factor=999.0)  # suppress detection
    out = ema.process(signal, SAMPLE_RATE)
    assert out.filtered_signal.var() < signal.var()


def test_ema_low_alpha_produces_smoother_output():
    signal = flat_noisy_signal(noise_std=0.3)
    ema_slow = ExponentialMovingAverage(alpha=0.05, threshold_factor=999.0)
    ema_fast = ExponentialMovingAverage(alpha=0.5, threshold_factor=999.0)
    out_slow = ema_slow.process(signal, SAMPLE_RATE)
    out_fast = ema_fast.process(signal, SAMPLE_RATE)
    assert out_slow.filtered_signal.var() < out_fast.filtered_signal.var()


def test_ema_name_includes_alpha():
    ema = ExponentialMovingAverage(alpha=0.3)
    assert "0.3" in ema.name


# --- Kalman ---

def test_kalman_reduces_noise_on_static_signal():
    rng = np.random.default_rng(3)
    clean = np.ones(SIGNAL_LENGTH) * 0.5
    noisy = clean + rng.normal(0, 0.1, SIGNAL_LENGTH)
    kf = KalmanFilter(threshold=99.0)
    out = kf.process(noisy, SAMPLE_RATE)
    # Filtered signal should track the true value more closely than raw
    err_filtered = np.mean((out.filtered_signal - clean) ** 2)
    err_raw = np.mean((noisy - clean) ** 2)
    assert err_filtered < err_raw


def test_kalman_name():
    kf = KalmanFilter()
    assert kf.name == "Kalman"


# --- ZScore ---

def test_zscore_detects_isolated_spike():
    signal = flat_noisy_signal(noise_std=0.02)
    signal[500:530] = 2.0  # large spike well above noise
    zs = AdaptiveZScoreDetector(window_s=2.0, z_threshold=2.5, min_event_ms=100.0)
    out = zs.process(signal, SAMPLE_RATE)
    assert out.detection_mask[510:530].sum() > 0, "ZScore should detect the spike"


def test_zscore_suppresses_short_events():
    signal = flat_noisy_signal(noise_std=0.01)
    signal[500] = 5.0  # single-sample spike — too short to pass min_event_ms=50
    zs = AdaptiveZScoreDetector(window_s=1.0, z_threshold=2.5, min_event_ms=50.0)
    out = zs.process(signal, SAMPLE_RATE)
    # The single-sample event should be suppressed by min-duration enforcement
    assert out.detection_mask[500] == 0


def test_zscore_name_includes_threshold():
    zs = AdaptiveZScoreDetector(z_threshold=3.0)
    assert "3.0" in zs.name


# --- Helper functions ---

def test_mask_to_onsets_empty():
    mask = np.zeros(100, dtype=int)
    assert len(_mask_to_onsets(mask)) == 0


def test_mask_to_onsets_detects_rising_edges():
    mask = np.array([0, 0, 1, 1, 0, 1, 0])
    onsets = _mask_to_onsets(mask)
    np.testing.assert_array_equal(onsets, [2, 5])


def test_mask_to_onsets_single_event():
    mask = np.array([1, 1, 1, 0, 0])
    onsets = _mask_to_onsets(mask)
    np.testing.assert_array_equal(onsets, [0])


def test_enforce_min_duration_removes_short_event():
    mask = np.array([0, 1, 1, 0, 0, 0, 0], dtype=int)  # event of length 2
    result = _enforce_min_duration(mask, min_samples=5)
    assert result.sum() == 0


def test_enforce_min_duration_keeps_long_event():
    mask = np.array([0, 1, 1, 1, 1, 1, 0], dtype=int)  # event of length 5
    result = _enforce_min_duration(mask, min_samples=5)
    assert result.sum() == 5


def test_enforce_min_duration_mixed_events():
    mask = np.array([1, 1, 0, 0, 0, 1, 1, 1, 1, 1], dtype=int)  # short (2) + long (5)
    result = _enforce_min_duration(mask, min_samples=3)
    # Short event removed, long kept
    assert result[:2].sum() == 0
    assert result[5:].sum() == 5
