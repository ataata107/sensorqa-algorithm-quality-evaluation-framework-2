"""Synthetic sensor data generator with realistic behavioral patterns."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class BehaviorPattern:
    """Models a user interaction event on a sensing system."""
    onset_s: float
    duration_s: float
    amplitude: float
    pattern_type: str  # "tap", "swipe", "hold", "gesture"


@dataclass
class SensorStream:
    """A labeled sensor time-series for algorithm evaluation."""
    signal: np.ndarray
    ground_truth: np.ndarray
    event_labels: np.ndarray  # 1 where an event is active, 0 elsewhere
    event_onsets: list[int]   # sample indices where events begin
    sample_rate_hz: float
    noise_std: float
    drift_rate: float
    scenario_name: str


def _generate_behavior_events(
    duration_s: float,
    sample_rate: float,
    rng: np.random.Generator,
) -> list[BehaviorPattern]:
    """Generates a realistic sequence of user interaction events."""
    events = []
    t = rng.uniform(0.5, 1.5)
    while t < duration_s - 0.5:
        pattern_type = rng.choice(
            ["tap", "swipe", "hold", "gesture"],
            p=[0.4, 0.3, 0.2, 0.1],
        )
        duration_map = {"tap": 0.05, "swipe": 0.3, "hold": 0.8, "gesture": 0.5}
        amplitude_map = {"tap": 0.9, "swipe": 0.7, "hold": 0.5, "gesture": 0.8}
        events.append(BehaviorPattern(
            onset_s=t,
            duration_s=duration_map[pattern_type] * rng.uniform(0.7, 1.3),
            amplitude=amplitude_map[pattern_type] * rng.uniform(0.8, 1.0),
            pattern_type=pattern_type,
        ))
        inter_event_gap = rng.uniform(0.3, 1.5)
        t += duration_map[pattern_type] + inter_event_gap
    return events


def _build_clean_signal(
    events: list[BehaviorPattern],
    n_samples: int,
    sample_rate: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Renders behavioral events onto a clean time-series signal."""
    signal = np.zeros(n_samples)
    labels = np.zeros(n_samples, dtype=int)
    onsets = []

    for evt in events:
        onset_idx = int(evt.onset_s * sample_rate)
        duration_samples = int(evt.duration_s * sample_rate)
        end_idx = min(onset_idx + duration_samples, n_samples)
        if onset_idx >= n_samples:
            continue

        t_local = np.linspace(0, np.pi, end_idx - onset_idx)
        if evt.pattern_type == "tap":
            envelope = np.sin(t_local) ** 3
        elif evt.pattern_type == "swipe":
            envelope = np.sin(t_local) * (1 - 0.3 * np.cos(4 * t_local))
        elif evt.pattern_type == "hold":
            rise = int(0.1 * len(t_local))
            fall = int(0.1 * len(t_local))
            envelope = np.ones(len(t_local))
            envelope[:rise] = np.linspace(0, 1, rise)
            envelope[-fall:] = np.linspace(1, 0, fall)
        else:
            envelope = np.sin(t_local) * np.sin(3 * t_local + rng.uniform(0, np.pi))

        signal[onset_idx:end_idx] += evt.amplitude * envelope
        labels[onset_idx:end_idx] = 1
        onsets.append(onset_idx)

    signal = np.clip(signal, -1.0, 1.0)
    return signal, labels, onsets


def generate_sensor_stream(
    duration_s: float = 30.0,
    sample_rate_hz: float = 100.0,
    noise_std: float = 0.05,
    drift_rate: float = 0.001,
    spike_probability: float = 0.01,
    scenario_name: str = "default",
    seed: Optional[int] = 42,
) -> SensorStream:
    """
    Generates a realistic sensor data stream with behavioral events.

    The clean signal models user interactions (taps, swipes, holds, gestures).
    Noise, drift, and spikes simulate real sensor degradation conditions.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration_s * sample_rate_hz)
    t = np.arange(n_samples) / sample_rate_hz

    events = _generate_behavior_events(duration_s, sample_rate_hz, rng)
    clean_signal, event_labels, event_onsets = _build_clean_signal(
        events, n_samples, sample_rate_hz, rng
    )

    noise = rng.normal(0, noise_std, n_samples)
    drift = drift_rate * t
    spikes = np.where(
        rng.random(n_samples) < spike_probability,
        rng.choice([-1, 1], n_samples) * rng.uniform(0.3, 0.8, n_samples),
        0.0,
    )

    observed = clean_signal + noise + drift + spikes

    return SensorStream(
        signal=observed,
        ground_truth=clean_signal,
        event_labels=event_labels,
        event_onsets=event_onsets,
        sample_rate_hz=sample_rate_hz,
        noise_std=noise_std,
        drift_rate=drift_rate,
        scenario_name=scenario_name,
    )


def derive_quality_specs_from_behavior(streams: list[SensorStream]) -> dict:
    """
    Derives quality specifications from observed behavioral data distributions.

    Converts statistical properties of user interaction patterns into
    measurable quality thresholds that algorithm teams can consistently apply.
    """
    amplitudes = []
    durations = []
    inter_event_gaps = []

    for stream in streams:
        labels = stream.event_labels
        in_event = False
        start = 0
        for i, v in enumerate(labels):
            if v == 1 and not in_event:
                in_event = True
                start = i
            elif v == 0 and in_event:
                in_event = False
                duration_s = (i - start) / stream.sample_rate_hz
                durations.append(duration_s)
                segment = stream.signal[start:i]
                amplitudes.append(float(np.max(np.abs(segment))))
                if len(durations) > 1:
                    gap_s = (start - prev_end) / stream.sample_rate_hz  # noqa: F821
                    inter_event_gaps.append(gap_s)
                prev_end = i  # noqa: F841

    if not amplitudes:
        return {}

    amplitudes = np.array(amplitudes)
    durations = np.array(durations)

    return {
        "derived_from": f"{len(streams)} behavioral streams",
        "event_amplitude": {
            "mean": float(np.mean(amplitudes)),
            "p5": float(np.percentile(amplitudes, 5)),
            "p95": float(np.percentile(amplitudes, 95)),
            "detection_threshold": float(np.percentile(amplitudes, 20)),
        },
        "event_duration_s": {
            "mean": float(np.mean(durations)),
            "p5": float(np.percentile(durations, 5)),
            "p95": float(np.percentile(durations, 95)),
        },
        "implied_latency_budget_ms": float(np.percentile(durations, 5) * 1000 * 0.5),
        "implied_snr_floor_db": float(
            20 * np.log10(np.percentile(amplitudes, 20) / 0.05)
        ),
    }
