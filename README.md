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
  visualizer.py                 # Generates heatmap, bar chart, and degradation plots
main.py                         # CLI entry point with Rich-formatted report
tests/
  test_metrics.py               # Unit tests for all metric computations
  test_algorithms.py            # Output contract and per-algorithm behavior tests
  test_data_generator.py        # Stream generation, label correctness, spec derivation
  test_evaluator.py             # Config loading, gate logic, and integration tests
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

# Export visualizations (heatmap, metric bars, F1 degradation) to output/
python main.py --export output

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

## Visualizations

`--export <dir>` generates three plots:

- **`gate_heatmap.png`** — pass/fail matrix across every algorithm–scenario pair; immediately surfaces which algorithms are robust to noise
- **`metric_bars.png`** — grouped bar chart comparing average SNR, F1, latency, and drift per algorithm; exposes precision–recall tradeoffs
- **`f1_degradation.png`** — line plot of F1 score across scenarios ordered by severity; shows how each algorithm degrades as conditions worsen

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

| Algorithm | Strength | Weakness | Scenarios passed |
|---|---|---|---|
| **SMA-50ms** | Good recall, fast response | Degrades under drift | 2/4 |
| **Kalman** | Handles Gaussian noise well | High latency, RMSE sensitive | 1/4 |
| **ZScore-z2.5** | Near-perfect precision | High latency; recall collapses at high noise | 1/4 |
| **EMA-α0.15** | High precision, smooth output | Chronically low recall (misses short events) | 0/4 |

The results tell a clear tradeoff story: SMA wins on recall and speed; ZScore wins on precision but is too slow; EMA's recall problem is a disqualifier even in clean conditions.

## Quality Gates

| Gate | Threshold | Rationale |
|---|---|---|
| SNR | ≥ 5 dB | Minimum meaningful signal separation from noise |
| RMSE | ≤ 0.60 | Normalized error; allows moderate noise environments |
| Precision | ≥ 0.75 | At most 1 false positive per 4 detections |
| Recall | ≥ 0.75 | At most 1 missed event per 4 real events |
| Latency | ≤ 200 ms | Detection must arrive before the median event ends |
| Drift | ≤ 0.50 /min | Captures systematic error growth without penalizing transient noise |

## Running Tests

```bash
python -m pytest tests/ -v
```

75 tests across four test modules:

| Module | Tests | Coverage |
|---|---|---|
| `test_metrics.py` | 12 | All metric functions + end-to-end smoke test |
| `test_algorithms.py` | 21 | Output contract, per-algorithm behavior, helper functions |
| `test_data_generator.py` | 19 | Stream generation, label correctness, spec derivation |
| `test_evaluator.py` | 23 | Config loading, gate logic (all-pass, all-fail, boundary, partial), full pipeline integration |

`test_algorithms.py` covers the output contract shared by all algorithms (shape, binary mask, bounded onsets) plus per-algorithm invariants: SMA smooths variance, EMA low-alpha is smoother than high-alpha, Kalman MSE is lower than raw, ZScore detects spikes and suppresses sub-duration events, helper `_mask_to_onsets` and `_enforce_min_duration` work correctly.

`test_data_generator.py` covers length/shape correctness, binary event labels, onset-to-label consistency, seed determinism, noise level effect on residual variance, zero-corruption round-trip, and the full `derive_quality_specs_from_behavior` output structure and value ordering.

`test_evaluator.py` covers `load_config` structure validation, `check_gates` with all-pass, all-fail, partial-fail, and exact-boundary cases, full `run_evaluation` integration (report structure, count, derived specs, metric validity, gate results), and `_build_summary_table` aggregation and F1-descending sort order.
