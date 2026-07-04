"""
SensorQA: Algorithm Quality Evaluation Framework for Sensing Systems

CLI entry point. Runs the full evaluation pipeline and prints a formatted report.
"""

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from src.evaluator import run_evaluation, EvaluationReport
from src.visualizer import export_all

console = Console()


def print_banner():
    console.print(Panel.fit(
        "[bold cyan]SensorQA[/bold cyan] — Algorithm Quality Evaluation Framework\n"
        "[dim]Benchmarks sensing algorithms against behavioral quality specifications[/dim]",
        border_style="cyan",
    ))


def print_derived_specs(specs: dict):
    if not specs:
        return
    console.print("\n[bold yellow]Derived Quality Specifications[/bold yellow] "
                  "[dim](from behavioral data analysis)[/dim]")
    table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("Specification", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Streams analyzed", str(specs.get("derived_from", "—")))
    table.add_row("Event amplitude (mean)", f"{specs['event_amplitude']['mean']:.3f}")
    table.add_row("Event amplitude (p5–p95)",
                  f"{specs['event_amplitude']['p5']:.3f} – {specs['event_amplitude']['p95']:.3f}")
    table.add_row("Detection threshold (p20)",
                  f"{specs['event_amplitude']['detection_threshold']:.3f}")
    table.add_row("Event duration (mean)", f"{specs['event_duration_s']['mean']*1000:.1f} ms")
    table.add_row("Implied latency budget",
                  f"{specs['implied_latency_budget_ms']:.1f} ms")
    table.add_row("Implied SNR floor",
                  f"{specs['implied_snr_floor_db']:.1f} dB")
    console.print(table)


def print_summary_table(report: EvaluationReport):
    console.print("\n[bold yellow]Algorithm Summary[/bold yellow] "
                  "[dim](averaged across all scenarios)[/dim]")
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold cyan")
    table.add_column("Algorithm", style="bold")
    table.add_column("SNR (dB)", justify="right")
    table.add_column("RMSE", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Drift/min", justify="right")
    table.add_column("Scenarios ✓", justify="center")

    for row in report.summary_table:
        passed = row["scenarios_passed"]
        total = row["total_scenarios"]
        pass_str = (f"[green]{passed}/{total}[/green]" if passed == total
                    else f"[red]{passed}/{total}[/red]" if passed == 0
                    else f"[yellow]{passed}/{total}[/yellow]")
        table.add_row(
            row["algorithm"],
            str(row["avg_snr_db"]),
            str(row["avg_rmse"]),
            str(row["avg_precision"]),
            str(row["avg_recall"]),
            f"[bold]{row['avg_f1']}[/bold]",
            str(row["avg_latency_ms"]),
            str(row["avg_drift"]),
            pass_str,
        )
    console.print(table)


def print_gate_detail(report: EvaluationReport, verbose: bool = False):
    console.print("\n[bold yellow]Quality Gate Results[/bold yellow]")

    for algo_name in report.algorithm_names:
        algo_reports = [r for r in report.algorithm_reports if r.algorithm_name == algo_name]
        total = len(algo_reports)
        passed = sum(1 for r in algo_reports if r.overall_pass)
        status = "[green]PASS[/green]" if passed == total else (
            "[red]FAIL[/red]" if passed == 0 else "[yellow]PARTIAL[/yellow]"
        )
        console.print(f"\n  [bold]{algo_name}[/bold] — {status} ({passed}/{total} scenarios)")

        if verbose:
            for r in algo_reports:
                console.print(f"    [dim]{r.scenario}[/dim]")
                for g in r.gate_results:
                    icon = "[green]✓[/green]" if g.passed else "[red]✗[/red]"
                    console.print(
                        f"      {icon} {g.metric}: {g.value:.3f} "
                        f"(threshold {g.direction} {g.threshold})"
                    )


def main():
    parser = argparse.ArgumentParser(
        description="SensorQA: Algorithm Quality Evaluation Framework"
    )
    parser.add_argument(
        "--config", default="config/thresholds.yaml",
        help="Path to quality thresholds config (default: config/thresholds.yaml)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show per-scenario gate detail"
    )
    parser.add_argument(
        "--scenario", default=None,
        help="Filter to a specific scenario name"
    )
    parser.add_argument(
        "--export", default=None, metavar="DIR",
        help="Export visualizations (heatmap, bar charts, degradation plot) to DIR"
    )
    args = parser.parse_args()

    if not Path(args.config).exists():
        console.print(f"[red]Config file not found: {args.config}[/red]")
        sys.exit(1)

    print_banner()
    console.print(f"\n[dim]Config:[/dim] {args.config}")
    console.print("[dim]Running evaluation...[/dim]\n")

    report = run_evaluation(config_path=args.config)

    if args.scenario:
        report.algorithm_reports = [
            r for r in report.algorithm_reports if r.scenario == args.scenario
        ]
        if not report.algorithm_reports:
            console.print(f"[red]No results for scenario '{args.scenario}'[/red]")
            sys.exit(1)

    print_derived_specs(report.derived_specs)
    print_summary_table(report)
    print_gate_detail(report, verbose=args.verbose)

    total_pass = sum(1 for r in report.algorithm_reports if r.overall_pass)
    total = len(report.algorithm_reports)
    console.print(f"\n[bold]Overall:[/bold] {total_pass}/{total} algorithm–scenario "
                  f"combinations pass all quality gates.\n")

    if args.export:
        saved = export_all(report, output_dir=args.export)
        console.print(f"[bold green]Visualizations saved:[/bold green]")
        for path in saved:
            console.print(f"  • {path}")


if __name__ == "__main__":
    main()
