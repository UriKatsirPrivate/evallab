from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from evallab.cli import app

runner = CliRunner()
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_cli_info() -> None:
    res = runner.invoke(app, ["info"])
    assert res.exit_code == 0
    assert "evallab" in res.stdout


def test_cli_gate_holds_on_example_receipt_veto(tmp_path: Path) -> None:
    html_file = tmp_path / "gate.html"
    res = runner.invoke(
        app,
        [
            "gate",
            str(EXAMPLES / "baseline.jsonl"),
            str(EXAMPLES / "candidate.jsonl"),
            "--html",
            str(html_file),
        ],
    )
    assert res.exit_code == 1
    assert "HOLD" in res.stdout
    assert html_file.is_file()
    assert "ungrounded_receipt:r_fabricated" in html_file.read_text(encoding="utf-8")


def test_cli_calibrate_flags_uncalibrated_example(tmp_path: Path) -> None:
    html_file = tmp_path / "cal.html"
    res = runner.invoke(
        app,
        [
            "calibrate",
            str(EXAMPLES / "judge_calibration.jsonl"),
            "--html",
            str(html_file),
        ],
    )
    assert res.exit_code == 1
    assert "UNCALIBRATED" in res.stdout
    assert html_file.is_file()
    assert "Cohen" in html_file.read_text(encoding="utf-8")
