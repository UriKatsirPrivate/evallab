"""Typer CLI for evallab (`evallab run`, `evallab gate`, `evallab calibrate`, `evallab info`)."""

from __future__ import annotations

from pathlib import Path

import typer

from evallab.calibration import calibrate as run_calibrate
from evallab.gating import gate as run_gate
from evallab.io import load_jsonl, load_yaml_config, write_jsonl
from evallab.judges import GeminiJudge, Judge, MockJudge
from evallab.report import (
    render_calibration_html,
    render_calibration_markdown,
    render_gate_html,
    render_gate_markdown,
)
from evallab.runner import (
    DEFAULT_TRIAGE_SYSTEM_INSTRUCTION,
    GeminiTargetExecutor,
    MockTargetExecutor,
    TargetExecutor,
    run_suite,
)
from evallab.schemas import (
    CalibrationConfig,
    CalibrationSample,
    EvalCase,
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


def _load_prompt_file(path: Path | None) -> str:
    if path is None:
        return DEFAULT_TRIAGE_SYSTEM_INSTRUCTION
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"System prompt file not found: {resolved}")
    return resolved.read_text(encoding="utf-8").strip()


def _build_judge(
    judge_name: str,
    *,
    vertexai: bool,
    project: str | None,
    location: str,
) -> Judge | None:
    normalized = judge_name.strip().lower()
    if normalized in ("", "none", "off"):
        return None
    if normalized == "mock":
        return MockJudge(pass_substring="service")
    if normalized == "gemini-decision-2":
        return GeminiJudge(
            model="gemini-decision-2",
            use_decisions_api=True,
            vertexai=vertexai,
            project=project,
            location=location,
        )
    return GeminiJudge(
        model=judge_name,
        use_decisions_api=False,
        vertexai=vertexai,
        project=project,
        location=location,
    )


@app.command()
def info() -> None:
    """Show installed evallab version and commands."""
    typer.echo("evallab 0.1.0 — statistical regression gating & judge calibration")
    typer.echo("Commands: run, gate, calibrate, info")


@app.command()
def run(
    suite: Path = typer.Argument(..., help="Benchmark suite JSONL of EvalCase records."),
    model: str = typer.Option("gemini-helium", "--model", "-m", help="Baseline/target model ID."),
    candidate_model: str | None = typer.Option(
        None,
        "--candidate-model",
        help="Optional candidate model ID; when set, runs both and gates baseline vs. candidate.",
    ),
    out: Path | None = typer.Option(
        None, "--out", "-o", help="Output JSONL path (single-target mode)."
    ),
    out_dir: Path | None = typer.Option(
        None, "--out-dir", help="Output directory for baseline.jsonl / candidate.jsonl."
    ),
    system_prompt: Path | None = typer.Option(
        None, "--system-prompt", help="Optional text file with baseline system instruction."
    ),
    candidate_system_prompt: Path | None = typer.Option(
        None,
        "--candidate-system-prompt",
        help="Optional text file with candidate system instruction (enables A/B gate mode).",
    ),
    repeats: int = typer.Option(1, "--repeats", "-k", min=1, max=20, help="Trials per case."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Run only first N cases."),
    judge: str = typer.Option(
        "none",
        "--judge",
        help="Judge backend: none, mock, gemini-decision-2, gemini-helium, gemini-4-neon.",
    ),
    vertexai: bool = typer.Option(
        True, "--vertexai/--api-key", help="Use Vertex AI ADC (default) or GEMINI_API_KEY."
    ),
    project: str | None = typer.Option(None, "--project", help="GCP project ID for Vertex AI."),
    location: str = typer.Option("global", "--location", help="Vertex AI location."),
    thinking_level: str = typer.Option("low", "--thinking-level", help="Gemini thinking_level."),
    mock: bool = typer.Option(False, "--mock", help="Run offline deterministic MockTargetExecutor."),
    gate_config: Path | None = typer.Option(
        None, "--config", "-c", help="Optional YAML GateConfig when gating baseline vs. candidate."
    ),
    html_out: Path | None = typer.Option(None, "--html", help="Write Gate HTML report (A/B mode)."),
    md_out: Path | None = typer.Option(None, "--md", help="Write Gate Markdown report (A/B mode)."),
    json_out: Path | None = typer.Option(None, "--json", help="Write Gate JSON report (A/B mode)."),
) -> None:
    """Execute an EvalCase suite against Gemini (or mock) and emit EvalRecord JSONL."""
    try:
        cases = load_jsonl(suite, EvalCase)
        if limit is not None:
            cases = cases[:limit]
        if not cases:
            raise ValueError(f"No EvalCase records found in {suite}.")

        base_sys = _load_prompt_file(system_prompt)
        cand_sys = (
            _load_prompt_file(candidate_system_prompt)
            if candidate_system_prompt is not None
            else base_sys
        )
        judge_impl = _build_judge(judge, vertexai=vertexai, project=project, location=location)

        def _make_executor(target_model: str, sys_inst: str) -> TargetExecutor:
            if mock:
                return MockTargetExecutor(model_name=target_model)
            return GeminiTargetExecutor(
                model=target_model,
                system_instruction=sys_inst,
                vertexai=vertexai,
                project=project,
                location=location,
                thinking_level=thinking_level or None,
            )

        ab_mode = candidate_model is not None or candidate_system_prompt is not None
        if not ab_mode:
            target_out = out or (
                (out_dir / f"{model}.jsonl") if out_dir is not None else Path(f"runs/{model}.jsonl")
            )
            records = run_suite(
                cases,
                _make_executor(model, base_sys),
                repeats=repeats,
                judge=judge_impl,
            )
            written = write_jsonl(target_out, records)
            typer.echo(f"Wrote {len(records)} EvalRecord trials for {model} -> {written}")
            return

        cand_m = candidate_model or model
        target_dir = out_dir or Path("reports/run")
        base_records = run_suite(
            cases,
            _make_executor(model, base_sys),
            repeats=repeats,
            judge=judge_impl,
        )
        cand_records = run_suite(
            cases,
            _make_executor(cand_m, cand_sys),
            repeats=repeats,
            judge=judge_impl,
        )
        write_jsonl(target_dir / "baseline.jsonl", base_records)
        write_jsonl(target_dir / "candidate.jsonl", cand_records)

        gate_cfg = load_yaml_config(gate_config, GateConfig) if gate_config else GateConfig()
        report = run_gate(base_records, cand_records, gate_cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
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
