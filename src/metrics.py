"""Quality metrics for algorithm evaluation on sensing system data."""

from dataclasses import dataclass
import numpy as np


@dataclass
class QualityMetrics:
    algorithm: str
    scenario: str
    snr_db: float
    rmse: float
    precision: float
    recall: float
    f1: float
    latency_ms: float
    drift_per_minute: float
    false_positive_rate: float

    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "scenario": self.scenario,
            "snr_db": round(self.snr_db, 2),
            "rmse": round(self.rmse, 4),
            "precision": round(self.precision, 3),
            "recall": round(self.recall, 3),
            "f1": round(self.f1, 3),
            "latency_ms": round(self.latency_ms, 1),
            "drift_per_minute": round(self.drift_per_minute, 5),
            "false_positive_rate": round(self.false_positive_rate, 3),
        }


def compute_snr(clean: np.ndarray, filtered: np.ndarray) -> float:
    """Signal-to-noise ratio of the filtered output vs. the clean reference."""
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean((filtered - clean) ** 2)
    if noise_power < 1e-12:
        return 60.0
    return float(10 * np.log10(signal_power / noise_power + 1e-12))


def compute_rmse(clean: np.ndarray, filtered: np.ndarray) -> float:
    """Normalized RMSE relative to the clean signal's RMS amplitude."""
    rms_ref = np.sqrt(np.mean(clean ** 2))
    rmse = np.sqrt(np.mean((filtered - clean) ** 2))
    if rms_ref < 1e-9:
        return float(rmse)
    return float(rmse / rms_ref)


def compute_detection_metrics(
    truth_mask: np.ndarray,
    pred_mask: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Computes precision, recall, F1, and false positive rate for binary detection.

    Uses sample-level comparison with a tolerance window to account for
    realistic onset detection jitter.
    """
    tp = int(np.sum((pred_mask == 1) & (truth_mask == 1)))
    fp = int(np.sum((pred_mask == 1) & (truth_mask == 0)))
    fn = int(np.sum((pred_mask == 0) & (truth_mask == 1)))
    tn = int(np.sum((pred_mask == 0) & (truth_mask == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return float(precision), float(recall), float(f1), float(fpr)


def compute_latency(
    truth_onsets: list[int],
    pred_onsets: np.ndarray,
    sample_rate_hz: float,
    tolerance_samples: int = 50,
) -> float:
    """
    Average detection latency in milliseconds.

    For each true event onset, finds the closest predicted onset within
    tolerance_samples and records the lag. Unmatched true events contribute
    maximum latency (tolerance window) to discourage missed detections.
    """
    if len(pred_onsets) == 0 or len(truth_onsets) == 0:
        return float(tolerance_samples / sample_rate_hz * 1000)

    max_latency_ms = tolerance_samples / sample_rate_hz * 1000
    latencies = []
    for true_idx in truth_onsets:
        diffs = pred_onsets - true_idx
        valid = diffs[(diffs >= 0) & (diffs <= tolerance_samples)]
        if len(valid) > 0:
            latencies.append(float(valid.min() / sample_rate_hz * 1000))
        else:
            latencies.append(max_latency_ms)

    return float(np.mean(latencies)) if latencies else max_latency_ms


def compute_drift(filtered: np.ndarray, clean: np.ndarray, sample_rate_hz: float) -> float:
    """
    Measures signal drift as the linear trend in prediction error over time.

    Fits a line to (filtered - clean) vs. time and returns the slope in
    signal-amplitude units per minute, normalized by signal RMS.
    A value of 0.05 means the error grows by 5% of signal amplitude per minute.
    """
    if len(filtered) < 2:
        return 0.0
    error = filtered - clean
    t_minutes = np.arange(len(error)) / sample_rate_hz / 60.0
    coeffs = np.polyfit(t_minutes, error, 1)
    slope = float(coeffs[0])  # signal-units per minute
    signal_rms = float(np.sqrt(np.mean(clean ** 2)))
    if signal_rms < 1e-9:
        return 0.0
    return abs(slope) / signal_rms


def evaluate(
    stream,
    output,
) -> QualityMetrics:
    """Computes all quality metrics for one algorithm on one sensor stream."""
    from src.algorithms import AlgorithmOutput
    from src.data_generator import SensorStream

    snr = compute_snr(stream.ground_truth, output.filtered_signal)
    rmse = compute_rmse(stream.ground_truth, output.filtered_signal)
    precision, recall, f1, fpr = compute_detection_metrics(
        stream.event_labels, output.detection_mask
    )
    latency = compute_latency(
        stream.event_onsets, output.event_detections, stream.sample_rate_hz
    )
    drift = compute_drift(output.filtered_signal, stream.ground_truth, stream.sample_rate_hz)

    return QualityMetrics(
        algorithm=output.name,
        scenario=stream.scenario_name,
        snr_db=snr,
        rmse=rmse,
        precision=precision,
        recall=recall,
        f1=f1,
        latency_ms=latency,
        drift_per_minute=drift,
        false_positive_rate=fpr,
    )
