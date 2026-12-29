from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from evallab import CalibrationSample, CaseComparison, EvalRecord, PairwiseFlipSample, load_labeled_keys
from evallab.cli import _build_judge, app
from evallab.io import load_jsonl, write_jsonl


def test_cli_info(cli_runner: CliRunner) -> None:
    res = cli_runner.invoke(app, ["info"])
    assert res.exit_code == 0
    assert "evallab" in res.stdout


def test_cli_gate_ship_hold_artifacts_and_errors(
    cli_runner: CliRunner, examples_dir: Path, tmp_path: Path
) -> None:
    # HOLD (exit 1) with HTML/MD/JSON artifacts
    html_file = tmp_path / "gate.html"
    md_file = tmp_path / "gate.md"
    json_file = tmp_path / "gate.json"
    res = cli_runner.invoke(
        app,
        [
            "gate",
            str(examples_dir / "baseline.jsonl"),
            str(examples_dir / "candidate.jsonl"),
            "--html",
            str(html_file),
            "--md",
            str(md_file),
            "--json",
            str(json_file),
        ],
    )
    assert res.exit_code == 1
    assert "HOLD" in res.stdout
    assert html_file.is_file() and md_file.is_file() and json_file.is_file()
    assert "ungrounded_receipt:r_fabricated" in html_file.read_text(encoding="utf-8")

    # SHIP (exit 0) with custom YAML config
    base_p = write_jsonl(
        tmp_path / "base.jsonl",
        [EvalRecord(case_id=f"c{i}", passed=(i < 5)) for i in range(6)],
    )
    cand_p = write_jsonl(
        tmp_path / "cand.jsonl",
        [EvalRecord(case_id=f"c{i}", passed=True) for i in range(6)],
    )
    cfg_p = tmp_path / "gate.yaml"
    cfg_p.write_text("bootstrap_samples: 200\nmin_delta: 0.0\n", encoding="utf-8")
    res_ship = cli_runner.invoke(app, ["gate", str(base_p), str(cand_p), "--config", str(cfg_p)])
    assert res_ship.exit_code == 0
    assert "SHIP" in res_ship.stdout

    # Exit 2 on missing file or bad YAML
    res_missing = cli_runner.invoke(app, ["gate", str(tmp_path / "nope.jsonl"), str(cand_p)])
    assert res_missing.exit_code == 2

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("min_delta: [unclosed\n", encoding="utf-8")
    res_bad_yaml = cli_runner.invoke(app, ["gate", str(base_p), str(cand_p), "--config", str(bad_cfg)])
    assert res_bad_yaml.exit_code == 2


def test_cli_calibrate_pass_fail_flips_config_and_errors(
    cli_runner: CliRunner, examples_dir: Path, tmp_path: Path
) -> None:
    html_file = tmp_path / "cal.html"
    md_file = tmp_path / "cal.md"
    json_file = tmp_path / "cal.json"
    res = cli_runner.invoke(
        app,
        [
            "calibrate",
            str(examples_dir / "judge_calibration.jsonl"),
            "--html",
            str(html_file),
            "--md",
            str(md_file),
            "--json",
            str(json_file),
        ],
    )
    assert res.exit_code == 1
    assert "UNCALIBRATED" in res.stdout
    assert html_file.is_file() and md_file.is_file() and json_file.is_file()
    assert "Cohen" in html_file.read_text(encoding="utf-8")

    # CALIBRATED (exit 0) with --flips and --config
    good_p = write_jsonl(
        tmp_path / "good.jsonl",
        [
            CalibrationSample(
                case_id=f"c{i}",
                human_pass=(i < 5),
                judge_pass=(i < 5),
                judge_probability=0.95 if i < 5 else 0.05,
                judge_model="gemini-decision-2",
            )
            for i in range(10)
        ],
    )
    flips_p = write_jsonl(
        tmp_path / "flips.jsonl",
        [PairwiseFlipSample(case_id="c0", winner_ab="A", winner_ba="A")],
    )
    cfg_p = tmp_path / "cal.yaml"
    cfg_p.write_text("min_kappa: 0.70\nmax_position_flip_rate: 0.10\n", encoding="utf-8")
    res_ok = cli_runner.invoke(
        app, ["calibrate", str(good_p), "--flips", str(flips_p), "--config", str(cfg_p)]
    )
    assert res_ok.exit_code == 0
    assert "CALIBRATED" in res_ok.stdout

    # Exit 2 on invalid path
    res_err = cli_runner.invoke(app, ["calibrate", str(tmp_path / "missing.jsonl")])
    assert res_err.exit_code == 2


def test_cli_run_flag_validation_candidate_prompt_and_hold(
    cli_runner: CliRunner, examples_dir: Path, tmp_path: Path
) -> None:
    suite_path = examples_dir / "cloud_logging_triage_100.jsonl"

    # Reject --out in A/B mode
    res_ab_out = cli_runner.invoke(
        app,
        [
            "run",
            str(suite_path),
            "--mock",
            "--candidate-model",
            "gemini-4-neon",
            "--out",
            str(tmp_path / "bad.jsonl"),
        ],
    )
    assert res_ab_out.exit_code == 2

    # Reject A/B-only flags in single-target mode
    res_single_html = cli_runner.invoke(
        app,
        [
            "run",
            str(suite_path),
            "--mock",
            "--html",
            str(tmp_path / "bad.html"),
        ],
    )
    assert res_single_html.exit_code == 2

    # A/B mode triggered via --candidate-system-prompt with --config causing HOLD (exit 1)
    cand_sys = tmp_path / "cand_sys.txt"
    cand_sys.write_text("Candidate prompt", encoding="utf-8")
    strict_cfg = tmp_path / "strict.yaml"
    strict_cfg.write_text("min_delta: 0.5\nbootstrap_samples: 200\n", encoding="utf-8")
    res_hold = cli_runner.invoke(
        app,
        [
            "run",
            str(suite_path),
            "--mock",
            "--limit",
            "3",
            "--quiet",
            "--candidate-system-prompt",
            str(cand_sys),
            "--out-dir",
            str(tmp_path / "ab_hold"),
            "--config",
            str(strict_cfg),
        ],
    )
    assert res_hold.exit_code == 1
    assert "HOLD" in res_hold.stdout


def test_cli_score_judge_without_calibrate_and_label_flags(
    cli_runner: CliRunner, examples_dir: Path, tmp_path: Path
) -> None:
    suite_path = examples_dir / "cloud_logging_triage_100.jsonl"
    run_out = tmp_path / "run.jsonl"
    assert (
        cli_runner.invoke(
            app, ["run", str(suite_path), "--mock", "--limit", "3", "--quiet", "--out", str(run_out)]
        ).exit_code
        == 0
    )

    # label with --suite, --limit, and --no-resume
    labels_out = tmp_path / "labels.jsonl"
    r1 = cli_runner.invoke(
        app,
        [
            "label",
            str(run_out),
            "--suite",
            str(suite_path),
            "--limit",
            "2",
            "--out",
            str(labels_out),
        ],
        input="p\nf\n",
    )
    assert r1.exit_code == 0, r1.stdout
    assert len(load_jsonl(labels_out, CalibrationSample)) == 2

    # --no-resume allows labeling again even though file exists
    r2 = cli_runner.invoke(
        app,
        [
            "label",
            str(run_out),
            "--limit",
            "1",
            "--no-resume",
            "--out",
            str(labels_out),
        ],
        input="p\n",
    )
    assert r2.exit_code == 0, r2.stdout
    assert len(load_jsonl(labels_out, CalibrationSample)) == 3

    # score-judge without --calibrate succeeds with exit 0
    scored_out = tmp_path / "scored.jsonl"
    r_score_only = cli_runner.invoke(
        app,
        [
            "score-judge",
            str(labels_out),
            "--judge",
            "mock",
            "--quiet",
            "--out",
            str(scored_out),
        ],
    )
    assert r_score_only.exit_code == 0, r_score_only.stdout
    assert scored_out.is_file()

    # score-judge rejects --html / --flips / --config without --calibrate (exit 2)
    r_bad_flags = cli_runner.invoke(
        app,
        [
            "score-judge",
            str(labels_out),
            "--judge",
            "mock",
            "--html",
            str(tmp_path / "unused.html"),
        ],
    )
    assert r_bad_flags.exit_code == 2


def test_cli_catches_and_redacts_unexpected_provider_errors(
    cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _ProviderError(Exception):
        pass

    def _boom(*args, **kwargs):
        raise _ProviderError("HTTP 401 x-goog-api-key: secret_abc_123 ya29.oauth_tok_999")

    monkeypatch.setattr("evallab.cli.run_gate", _boom)
    base_p = write_jsonl(tmp_path / "b.jsonl", [EvalRecord(case_id="c1", passed=True)])
    cand_p = write_jsonl(tmp_path / "c.jsonl", [EvalRecord(case_id="c1", passed=True)])
    res = cli_runner.invoke(app, ["gate", str(base_p), str(cand_p)])
    assert res.exit_code == 2
    combined = res.stdout + (res.stderr or "")
    assert "secret_abc_123" not in combined
    assert "oauth_tok_999" not in combined
    assert "[REDACTED]" in combined


def test_cli_catches_report_write_errors_and_strips_judge_whitespace(
    cli_runner: CliRunner, tmp_path: Path
) -> None:
    assert CaseComparison is not None
    assert callable(load_labeled_keys)

    judge = _build_judge("  gemini-helium  ", vertexai=True, project=None, location="global")
    assert judge is not None and judge.model == "gemini-helium"

    # Passing a directory path to --html triggers IsADirectoryError inside _emit_report -> exit 2
    base_p = write_jsonl(tmp_path / "b.jsonl", [EvalRecord(case_id="c1", passed=True)])
    cand_p = write_jsonl(tmp_path / "c.jsonl", [EvalRecord(case_id="c1", passed=True)])
    dir_as_file = tmp_path / "existing_dir"
    dir_as_file.mkdir()
    res = cli_runner.invoke(
        app, ["gate", str(base_p), str(cand_p), "--html", str(dir_as_file)]
    )
    assert res.exit_code == 2
    assert "Error:" in (res.stdout + (res.stderr or ""))
