"""Typer CLI for evallab (`run`, `gate`, `label`, `probe-bias`, `score-judge`, `calibrate`, `info`)."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path
import re

import typer

from evallab.calibration import calibrate as run_calibrate
from evallab.gating import gate as run_gate
from evallab.io import DEFAULT_MAX_YAML_BYTES, load_jsonl, load_yaml_config, write_jsonl
from evallab.judges import GeminiJudge, MockJudge
from evallab.labeling import build_blinded_queue, load_labeled_keys, run_blinded_labeling
from evallab.probes import run_position_bias_probes, score_calibration_samples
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


_SECRET_RE = re.compile(
    r"(?:(key|api_key|token)=[^\s&'\"<>]+|AIza[0-9A-Za-z_-]{20,}|pypi-[0-9A-Za-z_-]{20,}|Bearer\s+[A-Za-z0-9._~+/=-]+)",
    re.IGNORECASE,
)


def _redact_secrets(text: str) -> str:
    """Scrub potential credentials from error messages before printing to stderr."""
    return _SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]" if m.group(1) else "[REDACTED]", text)


def _safe_model_output_path(base_dir: Path, model: str) -> Path:
    """Derive a safe JSONL filename inside base_dir without allowing path traversal."""
    root = base_dir.resolve()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._-") or "model"
    target = (root / f"{slug}.jsonl").resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Unsafe model identifier for output path: {model!r}")
    return target


def _write_text(path: Path, content: str) -> None:
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(content, encoding="utf-8")


def _load_prompt_file(path: Path | None, *, max_bytes: int = DEFAULT_MAX_YAML_BYTES) -> str:
    if path is None:
        return DEFAULT_TRIAGE_SYSTEM_INSTRUCTION
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"System prompt file not found: {resolved}")
    size = resolved.stat().st_size
    if size > max_bytes:
        raise ValueError(
            f"System prompt file '{resolved.name}' ({size} bytes) exceeds limit ({max_bytes} bytes)."
        )
    return resolved.read_text(encoding="utf-8").strip()


def _build_judge(
    judge_name: str,
    *,
    vertexai: bool,
    project: str | None,
    location: str,
) -> GeminiJudge | MockJudge | None:
    normalized = judge_name.strip().lower()
    if normalized in ("", "none", "off"):
        return None
    if normalized == "mock":
        return MockJudge(pass_substring="service")
    if normalized == "mock-biased":
        return MockJudge(pass_substring="service", model="mock-biased", always_pick_slot="A")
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
    try:
        ver = pkg_version("evallab")
    except PackageNotFoundError:
        ver = "0.1.2"
    typer.echo(f"evallab {ver} — statistical regression gating & judge calibration")
    typer.echo("Commands: run, gate, label, probe-bias, score-judge, calibrate, info")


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
    workers: int = typer.Option(
        1, "--workers", "-w", min=1, max=32, help="Concurrent worker threads for execution."
    ),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress stderr progress lines."),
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

        def _make_progress(label: str):
            if quiet:
                return None

            def _cb(done: int, total: int, rec: EvalRecord) -> None:
                status = "PASS" if rec.passed else "FAIL"
                lat = f", {rec.latency_ms:.0f}ms" if rec.latency_ms is not None else ""
                typer.echo(f"[{done}/{total}] {label} {rec.case_id} ({status}{lat})", err=True)

            return _cb

        ab_mode = candidate_model is not None or candidate_system_prompt is not None
        if not ab_mode:
            target_out = out or _safe_model_output_path(out_dir or Path("runs"), model)
            records = run_suite(
                cases,
                _make_executor(model, base_sys),
                repeats=repeats,
                judge=judge_impl,
                max_workers=workers,
                on_progress=_make_progress(model),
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
            max_workers=workers,
            on_progress=_make_progress(f"base:{model}"),
        )
        cand_records = run_suite(
            cases,
            _make_executor(cand_m, cand_sys),
            repeats=repeats,
            judge=judge_impl,
            max_workers=workers,
            on_progress=_make_progress(f"cand:{cand_m}"),
        )
        write_jsonl(target_dir / "baseline.jsonl", base_records)
        write_jsonl(target_dir / "candidate.jsonl", cand_records)

        gate_cfg = load_yaml_config(gate_config, GateConfig) if gate_config else GateConfig()
        report = run_gate(base_records, cand_records, gate_cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {_redact_secrets(str(exc))}", err=True)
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
def label(
    inputs: list[Path] = typer.Argument(
        ..., help="One or more EvalRecord JSONL files to review blindly."
    ),
    out: Path = typer.Option(
        Path("labels/human_labels.jsonl"),
        "--out",
        "-o",
        help="Output CalibrationSample JSONL (appends incrementally for safe resume).",
    ),
    suite: Path | None = typer.Option(
        None, "--suite", "-s", help="Optional EvalCase suite JSONL for prompt/rubric lookup."
    ),
    seed: int = typer.Option(42, "--seed", help="Deterministic shuffle seed."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Max items to review this session."),
    resume: bool = typer.Option(
        True, "--resume/--no-resume", help="Skip items already present in --out."
    ),
    show_invariants: bool = typer.Option(
        True,
        "--show-invariants/--hide-invariants",
        help="Display deterministic invariant check status alongside output.",
    ),
) -> None:
    """Fast blinded terminal labeling CLI writing human CalibrationSample JSONL."""
    try:
        records_by_source = [(str(p), load_jsonl(p, EvalRecord)) for p in inputs]
        suite_cases = load_jsonl(suite, EvalCase) if suite is not None else None
        already = load_labeled_keys(out) if resume else set()
        queue = build_blinded_queue(
            records_by_source,
            suite_cases=suite_cases,
            seed=seed,
            already_labeled_keys=already,
            limit=limit,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {_redact_secrets(str(exc))}", err=True)
        raise typer.Exit(code=2) from exc

    if not queue:
        typer.echo(f"No unlabeled items remaining (already labeled: {len(already)}).")
        return

    typer.echo(
        f"Starting blinded review: {len(queue)} item(s) queued "
        f"(skipped {len(already)} already labeled; writing to {out.resolve()})."
    )
    labeled = run_blinded_labeling(queue, out, show_invariants=show_invariants)
    typer.echo(f"Completed session: recorded {len(labeled)} label(s) -> {out.resolve()}")


@app.command("probe-bias")
def probe_bias(
    baseline: Path = typer.Argument(..., help="Baseline EvalRecord JSONL."),
    candidate: Path = typer.Argument(..., help="Candidate EvalRecord JSONL."),
    out: Path = typer.Option(
        Path("reports/position_flips.jsonl"),
        "--out",
        "-o",
        help="Output PairwiseFlipSample JSONL (feeds `evallab calibrate --flips`).",
    ),
    judge: str = typer.Option(
        "gemini-decision-2",
        "--judge",
        help="Pairwise judge backend: gemini-decision-2, gemini-helium, gemini-4-neon, mock, mock-biased.",
    ),
    suite: Path | None = typer.Option(
        None, "--suite", "-s", help="Optional EvalCase suite JSONL for prompt/rubric fallback."
    ),
    workers: int = typer.Option(1, "--workers", "-w", min=1, max=32, help="Concurrent worker threads."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Probe only first N paired cases."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress stderr progress lines."),
    vertexai: bool = typer.Option(
        True, "--vertexai/--api-key", help="Use Vertex AI ADC (default) or GEMINI_API_KEY."
    ),
    project: str | None = typer.Option(None, "--project", help="GCP project ID for Vertex AI."),
    location: str = typer.Option("global", "--location", help="Vertex AI location."),
) -> None:
    """Run automated A/B vs. B/A order-swap probes to measure judge position bias."""
    try:
        base_records = load_jsonl(baseline, EvalRecord)
        cand_records = load_jsonl(candidate, EvalRecord)
        suite_cases = load_jsonl(suite, EvalCase) if suite is not None else None
        judge_impl = _build_judge(judge, vertexai=vertexai, project=project, location=location)
        if judge_impl is None:
            raise ValueError("probe-bias requires a judge (e.g. gemini-decision-2 or mock).")

        def _on_prog(done: int, total: int, sample: PairwiseFlipSample) -> None:
            flipped = (
                sample.winner_ab != "tie"
                and sample.winner_ba != "tie"
                and sample.winner_ab != sample.winner_ba
            )
            tag = "FLIP" if flipped else "stable"
            typer.echo(
                f"[{done}/{total}] {sample.case_id}: AB={sample.winner_ab} BA={sample.winner_ba} ({tag})",
                err=True,
            )

        summary = run_position_bias_probes(
            base_records,
            cand_records,
            judge_impl,
            suite_cases=suite_cases,
            max_workers=workers,
            limit=limit,
            on_progress=None if quiet else _on_prog,
        )
        written = write_jsonl(out, summary.samples)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {_redact_secrets(str(exc))}", err=True)
        raise typer.Exit(code=2) from exc

    typer.echo(
        f"# evallab Position-Bias Probe — `{judge_impl.model}`\n\n"
        f"- **Probes:** {summary.probe_count}\n"
        f"- **Flips / Flip Rate:** {summary.flip_count} / {summary.flip_rate:.1%} "
        f"(primacy={summary.primacy_flips}, recency={summary.recency_flips}, ties={summary.tie_pairs})\n"
        f"- **Output:** `{written}`"
    )


@app.command("score-judge")
def score_judge(
    labels: Path = typer.Argument(
        ..., help="Human-labeled CalibrationSample JSONL (e.g. produced by `evallab label`)."
    ),
    judge: str = typer.Option(
        "gemini-decision-2",
        "--judge",
        help="Judge backend: gemini-decision-2, gemini-helium, gemini-4-neon, mock.",
    ),
    out: Path = typer.Option(
        Path("reports/scored_labels.jsonl"),
        "--out",
        "-o",
        help="Output CalibrationSample JSONL scored by --judge.",
    ),
    suite: Path | None = typer.Option(
        None, "--suite", "-s", help="Optional EvalCase suite JSONL for prompt/rubric lookup."
    ),
    workers: int = typer.Option(1, "--workers", "-w", min=1, max=32, help="Concurrent worker threads."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress stderr progress lines."),
    run_cal: bool = typer.Option(
        False, "--calibrate", help="Immediately run `evallab calibrate` on the scored output."
    ),
    flips: Path | None = typer.Option(
        None, "--flips", help="Optional PairwiseFlipSample JSONL when --calibrate is set."
    ),
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Optional YAML CalibrationConfig when --calibrate is set."
    ),
    html_out: Path | None = typer.Option(None, "--html", help="Write Calibration HTML report."),
    md_out: Path | None = typer.Option(None, "--md", help="Write Calibration Markdown report."),
    json_out: Path | None = typer.Option(None, "--json", help="Write Calibration JSON report."),
    vertexai: bool = typer.Option(
        True, "--vertexai/--api-key", help="Use Vertex AI ADC (default) or GEMINI_API_KEY."
    ),
    project: str | None = typer.Option(None, "--project", help="GCP project ID for Vertex AI."),
    location: str = typer.Option("global", "--location", help="Vertex AI location."),
) -> None:
    """Re-score one human-labeled set with any Gemini judge for multi-judge calibration."""
    try:
        samples = load_jsonl(labels, CalibrationSample)
        suite_cases = load_jsonl(suite, EvalCase) if suite is not None else None
        judge_impl = _build_judge(judge, vertexai=vertexai, project=project, location=location)
        if judge_impl is None:
            raise ValueError("score-judge requires a judge (e.g. gemini-decision-2 or gemini-helium).")

        def _on_prog(done: int, total: int, s: CalibrationSample) -> None:
            match = "OK" if s.human_pass == s.judge_pass else "MISMATCH"
            typer.echo(
                f"[{done}/{total}] {judge_impl.model} {s.case_id} "
                f"(human={s.human_pass}, judge={s.judge_pass}, {match})",
                err=True,
            )

        scored = score_calibration_samples(
            samples,
            judge_impl,
            suite_cases=suite_cases,
            max_workers=workers,
            on_progress=None if quiet else _on_prog,
        )
        written = write_jsonl(out, scored)

        if not run_cal and html_out is None and md_out is None and json_out is None:
            typer.echo(f"Scored {len(scored)} samples with {judge_impl.model} -> {written}")
            return

        flip_samples = load_jsonl(flips, PairwiseFlipSample) if flips else None
        cal_cfg = load_yaml_config(config, CalibrationConfig) if config else CalibrationConfig()
        report = run_calibrate(scored, pairwise_flips=flip_samples, config=cal_cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {_redact_secrets(str(exc))}", err=True)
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
        typer.echo(f"Error: {_redact_secrets(str(exc))}", err=True)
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
        typer.echo(f"Error: {_redact_secrets(str(exc))}", err=True)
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
