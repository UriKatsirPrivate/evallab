"""Typer CLI for evallab (`evallab gate`, `evallab calibrate`, `evallab info`)."""

from __future__ import annotations

from pathlib import Path

import typer

from evallab.calibration import calibrate as run_calibrate
from evallab.gating import gate as run_gate
from evallab.io import load_jsonl, load_yaml_config
from evallab.report import (
    render_calibration_html,
    render_calibration_markdown,
    render_gate_html,
    render_gate_markdown,
)
from evallab.schemas import (
    CalibrationConfig,
    CalibrationSample,
    EvalRecord,
    GateConfig,
    PairwiseFlipSample,
)

app = typer.Typer(
    name="evallab",
    help="Statistical LLM regression gating and LLM-judge bias calibration.",
    no_args_is_help=True,
)


def _write_text(path: Path, content: str) -> None:
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(content, encoding="utf-8")


@app.command()
def info() -> None:
    """Show installed evallab version and commands."""
    typer.echo("evallab 0.1.0 — statistical regression gating & judge calibration")
    typer.echo("Commands: gate, calibrate, info")


@app.command()
def gate(
    baseline: Path = typer.Argument(..., help="Baseline JSONL trial records."),
    candidate: Path = typer.Argument(..., help="Candidate JSONL trial records."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Optional YAML GateConfig."),
    html_out: Path | None = typer.Option(None, "--html", help="Write self-contained HTML report."),
    md_out: Path | None = typer.Option(None, "--md", help="Write Markdown report."),
    json_out: Path | None = typer.Option(None, "--json", help="Write JSON report."),
) -> None:
    """Compare baseline vs. candidate runs and exit 0 (SHIP) or 1 (HOLD)."""
    try:
        base_records = load_jsonl(baseline, EvalRecord)
        cand_records = load_jsonl(candidate, EvalRecord)
        gate_cfg = load_yaml_config(config, GateConfig) if config else GateConfig()
        report = run_gate(base_records, cand_records, gate_cfg)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    md = render_gate_markdown(report)
    typer.echo(md)
    if html_out is not None:
        _write_text(html_out, render_gate_html(report))
    if md_out is not None:
        _write_text(md_out, md)
    if json_out is not None:
        _write_text(json_out, report.model_dump_json(indent=2) + "\n")

    if report.verdict != "SHIP":
        raise typer.Exit(code=1)


@app.command()
def calibrate(
    labels: Path = typer.Argument(..., help="JSONL of human-vs-judge CalibrationSample records."),
    flips: Path | None = typer.Option(
        None, "--flips", help="Optional JSONL of A/B vs. B/A PairwiseFlipSample probes."
    ),
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Optional YAML CalibrationConfig."
    ),
    html_out: Path | None = typer.Option(None, "--html", help="Write self-contained HTML report."),
    md_out: Path | None = typer.Option(None, "--md", help="Write Markdown report."),
    json_out: Path | None = typer.Option(None, "--json", help="Write JSON report."),
) -> None:
    """Audit an LLM judge against human labels and exit 0 (CALIBRATED) or 1 (UNCALIBRATED)."""
    try:
        samples = load_jsonl(labels, CalibrationSample)
        flip_samples = load_jsonl(flips, PairwiseFlipSample) if flips else None
        cal_cfg = load_yaml_config(config, CalibrationConfig) if config else CalibrationConfig()
        report = run_calibrate(samples, pairwise_flips=flip_samples, config=cal_cfg)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    md = render_calibration_markdown(report)
    typer.echo(md)
    if html_out is not None:
        _write_text(html_out, render_calibration_html(report))
    if md_out is not None:
        _write_text(md_out, md)
    if json_out is not None:
        _write_text(json_out, report.model_dump_json(indent=2) + "\n")

    if not report.calibrated:
        raise typer.Exit(code=1)
