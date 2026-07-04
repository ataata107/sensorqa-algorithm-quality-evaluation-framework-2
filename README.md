# SensorQA — Algorithm Quality Evaluation Framework

A framework for benchmarking sensing algorithms against behavioral quality specifications. It simulates realistic sensor data from user interaction patterns, runs multiple signal processing algorithms, computes structured quality metrics, and checks results against configurable quality gates.

## Motivation

Algorithm teams working with sensing hardware need consistent, measurable quality standards — not ad-hoc experiments. SensorQA treats quality evaluation as a data pipeline:

1. **Behavioral data → quality specifications** — statistical properties of user interactions (tap duration distributions, event amplitude percentiles) drive the thresholds that matter.
2. **Quality gates** — every algorithm is measured against the same specification set, making comparisons reproducible.
3. **Scenario stress testing** — algorithms are evaluated across noise levels and sensor degradation conditions, revealing which algorithms hold quality under real-world conditions.

## Architecture

```
config/thresholds.yaml          # Quality gates and test scenario definitions
src/
  data_generator.py             # Synthesizes sensor streams with behavioral events
  algorithms.py                 # SMA, EMA, Kalman, Adaptive Z-Score implementations
  metrics.py                    # SNR, RMSE, precision/recall, latency, drift
  evaluator.py                  # Orchestrates full pipeline, checks gates
main.py                         # CLI entry point with Rich-formatted report
tests/
  test_metrics.py               # Unit tests for all metric computations
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run evaluation with summary output
python main.py

# Show per-scenario gate detail for each algorithm
python main.py --verbose

# Evaluate a single scenario
python main.py --scenario low_noise --verbose

# Use a custom thresholds config
python main.py --config config/thresholds.yaml
```

## Quality Metrics

| Metric | Description |
|---|---|
| `snr_db` | Signal-to-noise ratio of filtered output vs. clean reference |
| `rmse` | Normalized RMSE (relative to signal RMS amplitude) |
| `precision` | Fraction of detected events that correspond to real events |
| `recall` | Fraction of real events that were detected |
| `latency_ms` | Average detection delay from event onset, in milliseconds |
| `drift_per_minute` | Linear trend in prediction error, normalized to signal amplitude |

## Behavioral Quality Specification Derivation

Rather than setting thresholds by intuition, `derive_quality_specs_from_behavior()` analyzes the observed distribution of events across all streams and returns data-driven specifications:

- **Detection threshold** — derived from the 20th percentile of event amplitudes (catches small events without triggering on noise)
- **Implied latency budget** — half the 5th-percentile event duration (an algorithm must detect before the event is half over)
- **Implied SNR floor** — computed from the amplitude distribution relative to typical noise levels

These derived specs can be fed back into the threshold configuration to create a closed-loop quality standard.

## Test Scenarios

| Scenario | Noise σ | Drift rate | Spike prob | Purpose |
|---|---|---|---|---|
| `low_noise` | 0.02 | 0.0 | 0.0 | Clean baseline |
| `moderate_noise` | 0.05 | 0.001 | 1% | Typical operating conditions |
| `high_noise` | 0.12 | 0.003 | 3% | Stress conditions |
| `sensor_degradation` | 0.08 | 0.008 | 5% | Aging sensor simulation |

## Algorithms

| Algorithm | Strength | Weakness |
|---|---|---|
| **SMA-50ms** | Good recall, fast response | Degrades under drift |
| **EMA-α0.15** | High precision, smooth | Misses short events (low recall) |
| **Kalman** | Theoretically optimal under Gaussian noise | Poor SNR if process/measurement noise poorly tuned |
| **ZScore-z2.5** | Near-perfect precision | Very high latency; recall collapses at high noise |

## Running Tests

```bash
python -m pytest tests/ -v
```

12 tests covering individual metric functions and an end-to-end smoke test across all algorithms and scenarios.
