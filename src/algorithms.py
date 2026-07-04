"""Signal processing algorithms for sensor data, evaluated against quality specs."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class AlgorithmOutput:
    name: str
    filtered_signal: np.ndarray
    event_detections: np.ndarray  # sample indices where events were detected
    detection_mask: np.ndarray    # 1 where algorithm believes event is active


class SensorAlgorithm(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def process(self, signal: np.ndarray, sample_rate_hz: float) -> AlgorithmOutput: ...


class SimpleMovingAverage(SensorAlgorithm):
    """Baseline: fixed-window moving average with static threshold detection."""

    def __init__(self, window_ms: float = 50.0, threshold: float = 0.15):
        self.window_ms = window_ms
        self.threshold = threshold

    @property
    def name(self) -> str:
        return f"SMA-{int(self.window_ms)}ms"

    def process(self, signal: np.ndarray, sample_rate_hz: float) -> AlgorithmOutput:
        window = max(1, int(self.window_ms * sample_rate_hz / 1000))
        kernel = np.ones(window) / window
        filtered = np.convolve(signal, kernel, mode="same")
        detection_mask = (np.abs(filtered) > self.threshold).astype(int)
        detections = _mask_to_onsets(detection_mask)
        return AlgorithmOutput(self.name, filtered, detections, detection_mask)


class ExponentialMovingAverage(SensorAlgorithm):
    """EMA with adaptive threshold tracking recent signal statistics."""

    def __init__(self, alpha: float = 0.15, threshold_factor: float = 3.0):
        self.alpha = alpha
        self.threshold_factor = threshold_factor

    @property
    def name(self) -> str:
        return f"EMA-α{self.alpha}"

    def process(self, signal: np.ndarray, sample_rate_hz: float) -> AlgorithmOutput:
        filtered = np.zeros_like(signal)
        filtered[0] = signal[0]
        for i in range(1, len(signal)):
            filtered[i] = self.alpha * signal[i] + (1 - self.alpha) * filtered[i - 1]

        # Adaptive threshold: mean + k*std computed over a sliding 1-second window
        window = int(sample_rate_hz)
        noise_floor = np.zeros_like(filtered)
        for i in range(len(filtered)):
            start = max(0, i - window)
            segment = filtered[start:i + 1]
            noise_floor[i] = np.mean(np.abs(segment)) + self.threshold_factor * np.std(segment)

        detection_mask = (np.abs(filtered) > noise_floor).astype(int)
        detections = _mask_to_onsets(detection_mask)
        return AlgorithmOutput(self.name, filtered, detections, detection_mask)


class KalmanFilter(SensorAlgorithm):
    """
    Scalar Kalman filter for optimal state estimation under Gaussian noise.
    Process model: x_k = x_{k-1} (constant signal assumption).
    """

    def __init__(self, process_noise: float = 1e-4, measurement_noise: float = 0.01,
                 threshold: float = 0.12):
        self.Q = process_noise
        self.R = measurement_noise
        self.threshold = threshold

    @property
    def name(self) -> str:
        return "Kalman"

    def process(self, signal: np.ndarray, sample_rate_hz: float) -> AlgorithmOutput:
        n = len(signal)
        filtered = np.zeros(n)
        P = 1.0
        x_hat = signal[0]

        for i in range(n):
            # Predict
            P_pred = P + self.Q
            # Update
            K = P_pred / (P_pred + self.R)
            x_hat = x_hat + K * (signal[i] - x_hat)
            P = (1 - K) * P_pred
            filtered[i] = x_hat

        detection_mask = (np.abs(filtered) > self.threshold).astype(int)
        detections = _mask_to_onsets(detection_mask)
        return AlgorithmOutput(self.name, filtered, detections, detection_mask)


class AdaptiveZScoreDetector(SensorAlgorithm):
    """
    Z-score anomaly detector with online mean/std estimation.
    Separates baseline from event regions using robust statistics.
    """

    def __init__(self, window_s: float = 2.0, z_threshold: float = 2.5,
                 min_event_ms: float = 30.0):
        self.window_s = window_s
        self.z_threshold = z_threshold
        self.min_event_ms = min_event_ms

    @property
    def name(self) -> str:
        return f"ZScore-z{self.z_threshold}"

    def process(self, signal: np.ndarray, sample_rate_hz: float) -> AlgorithmOutput:
        window = int(self.window_s * sample_rate_hz)
        min_event_samples = max(1, int(self.min_event_ms * sample_rate_hz / 1000))

        filtered = signal.copy()
        detection_mask = np.zeros(len(signal), dtype=int)

        for i in range(len(signal)):
            start = max(0, i - window)
            segment = signal[start:i + 1]
            mu = np.median(segment)
            mad = np.median(np.abs(segment - mu)) + 1e-9
            z = abs(signal[i] - mu) / (1.4826 * mad)
            if z > self.z_threshold:
                detection_mask[i] = 1

        # Enforce minimum event duration to suppress spurious detections
        detection_mask = _enforce_min_duration(detection_mask, min_event_samples)
        detections = _mask_to_onsets(detection_mask)

        return AlgorithmOutput(self.name, filtered, detections, detection_mask)


def _mask_to_onsets(mask: np.ndarray) -> np.ndarray:
    """Converts a binary detection mask to event onset sample indices."""
    onsets = []
    prev = 0
    for i, v in enumerate(mask):
        if v == 1 and prev == 0:
            onsets.append(i)
        prev = v
    return np.array(onsets, dtype=int)


def _enforce_min_duration(mask: np.ndarray, min_samples: int) -> np.ndarray:
    """Removes detections shorter than min_samples."""
    result = mask.copy()
    i = 0
    while i < len(mask):
        if mask[i] == 1:
            j = i
            while j < len(mask) and mask[j] == 1:
                j += 1
            if j - i < min_samples:
                result[i:j] = 0
            i = j
        else:
            i += 1
    return result


ALL_ALGORITHMS: list[SensorAlgorithm] = [
    SimpleMovingAverage(window_ms=50, threshold=0.15),
    ExponentialMovingAverage(alpha=0.15, threshold_factor=3.0),
    KalmanFilter(process_noise=1e-4, measurement_noise=0.01, threshold=0.12),
    AdaptiveZScoreDetector(window_s=2.0, z_threshold=2.5, min_event_ms=30.0),
]
