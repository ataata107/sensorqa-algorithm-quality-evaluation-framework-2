"""Unit tests for the synthetic sensor data generator."""

import numpy as np
import pytest

from src.data_generator import (
    generate_sensor_stream,
    derive_quality_specs_from_behavior,
    SensorStream,
)


# --- generate_sensor_stream ---

def test_output_is_sensor_stream():
    stream = generate_sensor_stream(duration_s=5.0, sample_rate_hz=100.0, seed=0)
    assert isinstance(stream, SensorStream)


def test_signal_length_matches_duration():
    duration_s = 10.0
    rate = 200.0
    stream = generate_sensor_stream(duration_s=duration_s, sample_rate_hz=rate, seed=0)
    assert len(stream.signal) == int(duration_s * rate)


def test_ground_truth_and_signal_same_length():
    stream = generate_sensor_stream(duration_s=5.0, seed=0)
    assert len(stream.signal) == len(stream.ground_truth)
    assert len(stream.signal) == len(stream.event_labels)


def test_event_labels_are_binary():
    stream = generate_sensor_stream(duration_s=10.0, seed=1)
    unique = set(np.unique(stream.event_labels))
    assert unique.issubset({0, 1})


def test_event_labels_have_some_events():
    stream = generate_sensor_stream(duration_s=30.0, seed=2)
    assert stream.event_labels.sum() > 0, "Expected at least some event samples"


def test_event_onsets_within_signal_bounds():
    stream = generate_sensor_stream(duration_s=10.0, seed=3)
    n = len(stream.signal)
    for onset in stream.event_onsets:
        assert 0 <= onset < n


def test_event_onsets_correspond_to_label_transitions():
    stream = generate_sensor_stream(duration_s=15.0, seed=4)
    for onset in stream.event_onsets:
        assert stream.event_labels[onset] == 1, f"Onset {onset} not in event region"


def test_seed_determinism():
    s1 = generate_sensor_stream(duration_s=5.0, seed=99)
    s2 = generate_sensor_stream(duration_s=5.0, seed=99)
    np.testing.assert_array_equal(s1.signal, s2.signal)
    np.testing.assert_array_equal(s1.event_labels, s2.event_labels)


def test_different_seeds_produce_different_streams():
    s1 = generate_sensor_stream(duration_s=5.0, seed=10)
    s2 = generate_sensor_stream(duration_s=5.0, seed=11)
    assert not np.array_equal(s1.signal, s2.signal)


def test_higher_noise_increases_signal_variance():
    s_low = generate_sensor_stream(duration_s=10.0, noise_std=0.01, seed=5)
    s_high = generate_sensor_stream(duration_s=10.0, noise_std=0.5, seed=5)
    # High-noise stream should have higher residual variance from ground truth
    residual_low = np.var(s_low.signal - s_low.ground_truth)
    residual_high = np.var(s_high.signal - s_high.ground_truth)
    assert residual_high > residual_low


def test_ground_truth_is_subset_of_observed_range():
    stream = generate_sensor_stream(duration_s=5.0, noise_std=0.0, drift_rate=0.0,
                                    spike_probability=0.0, seed=6)
    # With no noise/drift/spikes, signal and ground_truth should be identical
    np.testing.assert_allclose(stream.signal, stream.ground_truth, atol=1e-10)


def test_scenario_name_stored():
    stream = generate_sensor_stream(scenario_name="test_scenario", seed=0)
    assert stream.scenario_name == "test_scenario"


def test_sample_rate_stored():
    stream = generate_sensor_stream(sample_rate_hz=200.0, seed=0)
    assert stream.sample_rate_hz == 200.0


# --- derive_quality_specs_from_behavior ---

def test_derive_specs_returns_dict():
    streams = [generate_sensor_stream(duration_s=10.0, seed=i) for i in range(3)]
    specs = derive_quality_specs_from_behavior(streams)
    assert isinstance(specs, dict)


def test_derive_specs_has_required_keys():
    streams = [generate_sensor_stream(duration_s=15.0, seed=i) for i in range(4)]
    specs = derive_quality_specs_from_behavior(streams)
    assert "event_amplitude" in specs
    assert "event_duration_s" in specs
    assert "implied_latency_budget_ms" in specs
    assert "implied_snr_floor_db" in specs


def test_derive_specs_amplitude_percentile_ordering():
    streams = [generate_sensor_stream(duration_s=15.0, seed=i) for i in range(4)]
    specs = derive_quality_specs_from_behavior(streams)
    amp = specs["event_amplitude"]
    assert amp["p5"] <= amp["detection_threshold"] <= amp["mean"] <= amp["p95"]


def test_derive_specs_latency_budget_positive():
    streams = [generate_sensor_stream(duration_s=15.0, seed=i) for i in range(4)]
    specs = derive_quality_specs_from_behavior(streams)
    assert specs["implied_latency_budget_ms"] > 0.0


def test_derive_specs_snr_floor_positive():
    streams = [generate_sensor_stream(duration_s=15.0, seed=i) for i in range(4)]
    specs = derive_quality_specs_from_behavior(streams)
    assert specs["implied_snr_floor_db"] > 0.0


def test_derive_specs_empty_input():
    specs = derive_quality_specs_from_behavior([])
    assert specs == {}
