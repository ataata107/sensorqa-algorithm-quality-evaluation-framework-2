"""Generates quality evaluation visualizations: heatmap and per-metric bar charts."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

from src.evaluator import EvaluationReport


_PASS_COLOR = "#2ecc71"
_FAIL_COLOR = "#e74c3c"
_PARTIAL_COLOR = "#f39c12"


def _pass_matrix(report: EvaluationReport) -> np.ndarray:
    """Returns a (n_algos, n_scenarios) boolean matrix of overall gate pass."""
    n_a = len(report.algorithm_names)
    n_s = len(report.scenario_names)
    mat = np.zeros((n_a, n_s), dtype=bool)
    for r in report.algorithm_reports:
        ai = report.algorithm_names.index(r.algorithm_name)
        si = report.scenario_names.index(r.scenario)
        mat[ai, si] = r.overall_pass
    return mat


def _metric_matrix(report: EvaluationReport, metric: str) -> np.ndarray:
    """Returns a (n_algos, n_scenarios) float matrix for a given metric."""
    n_a = len(report.algorithm_names)
    n_s = len(report.scenario_names)
    mat = np.zeros((n_a, n_s))
    for r in report.algorithm_reports:
        ai = report.algorithm_names.index(r.algorithm_name)
        si = report.scenario_names.index(r.scenario)
        mat[ai, si] = getattr(r.metrics, metric)
    return mat


def plot_gate_heatmap(report: EvaluationReport, output_path: str) -> None:
    """Saves a pass/fail heatmap of (algorithm × scenario) quality gates."""
    mat = _pass_matrix(report).astype(float)
    n_a, n_s = mat.shape

    cmap = LinearSegmentedColormap.from_list("gate", [_FAIL_COLOR, _PASS_COLOR])

    fig, ax = plt.subplots(figsize=(max(6, n_s * 1.4), max(4, n_a * 1.0)))
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(n_s))
    ax.set_xticklabels(report.scenario_names, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(n_a))
    ax.set_yticklabels(report.algorithm_names, fontsize=10)

    for i in range(n_a):
        for j in range(n_s):
            label = "PASS" if mat[i, j] else "FAIL"
            color = "white"
            ax.text(j, i, label, ha="center", va="center", fontsize=9,
                    fontweight="bold", color=color)

    pass_patch = mpatches.Patch(color=_PASS_COLOR, label="Pass")
    fail_patch = mpatches.Patch(color=_FAIL_COLOR, label="Fail")
    ax.legend(handles=[pass_patch, fail_patch], loc="upper right",
              bbox_to_anchor=(1.18, 1.0), fontsize=9)

    ax.set_title("Quality Gate Results: Algorithm × Scenario", fontsize=13, pad=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(report: EvaluationReport, output_path: str) -> None:
    """Saves a grouped bar chart comparing algorithms across 4 key metrics."""
    metrics_to_plot = [
        ("snr_db", "SNR (dB)", True),
        ("f1", "F1 Score", True),
        ("latency_ms", "Latency (ms)", False),
        ("drift_per_minute", "Drift / min", False),
    ]

    n_a = len(report.algorithm_names)
    n_metrics = len(metrics_to_plot)
    colors = ["#3498db", "#e67e22", "#9b59b6", "#1abc9c"]

    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 4.5))

    for ax, (metric_attr, label, higher_is_better) in zip(axes, metrics_to_plot):
        avgs = []
        per_scenario = _metric_matrix(report, metric_attr)
        for ai in range(n_a):
            avgs.append(per_scenario[ai].mean())

        bars = ax.bar(range(n_a), avgs, color=colors[:n_a], alpha=0.85, edgecolor="white")
        ax.set_xticks(range(n_a))
        ax.set_xticklabels(
            [n.replace("-", "-\n") for n in report.algorithm_names],
            fontsize=8, rotation=15, ha="right"
        )
        ax.set_title(label, fontsize=11)
        arrow = "↑ better" if higher_is_better else "↓ better"
        ax.set_xlabel(arrow, fontsize=8, labelpad=2)

        for bar, val in zip(bars, avgs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01 * max(avgs),
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Algorithm Performance Comparison (mean across scenarios)", fontsize=12, y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_scenario_degradation(report: EvaluationReport, output_path: str) -> None:
    """Saves a line plot showing how each algorithm's F1 degrades across scenario severity."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#3498db", "#e67e22", "#9b59b6", "#1abc9c"]
    markers = ["o", "s", "^", "D"]

    f1_mat = _metric_matrix(report, "f1")

    for ai, (algo_name, color, marker) in enumerate(
        zip(report.algorithm_names, colors, markers)
    ):
        ax.plot(report.scenario_names, f1_mat[ai], label=algo_name,
                color=color, marker=marker, linewidth=2, markersize=7)

    ax.set_xlabel("Test Scenario (increasing severity →)", fontsize=10)
    ax.set_ylabel("F1 Score", fontsize=10)
    ax.set_title("F1 Score Degradation Across Scenario Severity", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def export_all(report: EvaluationReport, output_dir: str = "output") -> list[str]:
    """Generates all visualizations and returns a list of saved file paths."""
    paths = [
        os.path.join(output_dir, "gate_heatmap.png"),
        os.path.join(output_dir, "metric_bars.png"),
        os.path.join(output_dir, "f1_degradation.png"),
    ]
    plot_gate_heatmap(report, paths[0])
    plot_metric_bars(report, paths[1])
    plot_scenario_degradation(report, paths[2])
    return paths
