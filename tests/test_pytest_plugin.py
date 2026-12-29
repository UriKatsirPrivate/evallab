from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from evallab import CalibrationSample, EvalRecord, GateConfig, PairwiseFlipSample, ToolReceipt
from evallab.io import write_jsonl
from evallab.pytest_plugin import EvalLabCalibrateHelper, EvalLabGateHelper, _safe_child_path


@pytest.mark.evallab
def test_pytest_plugin_gate_ships_and_holds(
    evallab_gate: EvalLabGateHelper, examples_dir: Path
) -> None:
    base = [
        EvalRecord(case_id=f"c{i}", group_id=f"g{i}", passed=(i < 6), latency_ms=1000.0)
        for i in range(10)
    ]
    cand = [
        EvalRecord(case_id=f"c{i}", group_id=f"g{i}", passed=(i < 9), latency_ms=1050.0)
        for i in range(10)
    ]
    report = evallab_gate.assert_ship(base, cand, GateConfig(bootstrap_samples=200), name="upgrade_ok")
    assert report.verdict == "SHIP"

    # Non-asserting compare() returns HOLD without failing the test
    hold_rep = evallab_gate.compare(
        examples_dir / "baseline.jsonl",
        examples_dir / "candidate.jsonl",
        name="non_asserting_hold",
    )
    assert hold_rep.verdict == "HOLD"

    with pytest.raises(pytest.fail.Exception) as exc_info:
        evallab_gate.assert_ship(
            examples_dir / "baseline.jsonl",
            examples_dir / "candidate.jsonl",
            name="example_veto",
        )
    assert "HOLD" in str(exc_info.value)
    assert "ungrounded_receipt:r_fabricated" in str(exc_info.value)


@pytest.mark.evallab
def test_pytest_plugin_calibrate_pass_fail_audit_and_flips_path(
    evallab_calibrate: EvalLabCalibrateHelper, examples_dir: Path, tmp_path: Path
) -> None:
    good_samples = [
        CalibrationSample(
            case_id=f"s{i}",
            human_pass=(i < 5),
            judge_pass=(i < 5),
            judge_probability=0.95 if i < 5 else 0.05,
            judge_model="gemini-decision-2",
        )
        for i in range(10)
    ]
    flips_path = write_jsonl(
        tmp_path / "flips.jsonl",
        [PairwiseFlipSample(case_id="p1", winner_ab="A", winner_ba="A")],
    )
    rep = evallab_calibrate.assert_calibrated(
        good_samples, pairwise_flips=flips_path, name="good_judge"
    )
    assert rep.calibrated is True
    assert rep.position_probe_count == 1

    # Non-asserting audit() returns UNCALIBRATED without failing
    audit_rep = evallab_calibrate.audit(
        examples_dir / "judge_calibration.jsonl",
        name="audit_bad_judge",
    )
    assert audit_rep.calibrated is False

    with pytest.raises(pytest.fail.Exception) as exc_info:
        evallab_calibrate.assert_calibrated(
            examples_dir / "judge_calibration.jsonl",
            name="bad_judge",
        )
    assert "UNCALIBRATED" in str(exc_info.value)


def test_pytest_plugin_validates_overrides_sanitizes_ansi_and_blocks_traversal(
    tmp_path: Path, evallab_assert_invariants
) -> None:
    # _effective_config must enforce Pydantic constraints (not bypass via model_copy)
    bad_helper = EvalLabGateHelper(
        default_name="bad", max_latency_ratio_override=-0.5
    )
    with pytest.raises(ValidationError):
        bad_helper._effective_config(None)

    bad_delta_helper = EvalLabGateHelper(default_name="bad", min_delta_override=2.5)
    with pytest.raises(ValidationError):
        bad_delta_helper._effective_config(None)

    # Path traversal blocked by _safe_child_path
    with pytest.raises(ValueError, match="Refusing to write outside"):
        _safe_child_path(tmp_path, "../../escape.html")

    # ANSI sequences stripped in recorded summaries and invariant failure messages
    recorder: list[str] = []
    gate_helper = EvalLabGateHelper(default_name="x", _recorder=recorder)
    gate_helper.compare(
        [EvalRecord(case_id="c1", passed=True)],
        [EvalRecord(case_id="c1", passed=True)],
        GateConfig(bootstrap_samples=100),
        name="evil\x1b[31m\x1b]52;c;YQ==\x07",
    )
    assert "\x1b" not in recorder[0]
    assert "\x07" not in recorder[0]

    bad_ansi = EvalRecord(
        case_id="inv\x1b[31m",
        passed=True,
        cited_receipt_ids=["r\x1b[2Jfake"],
        receipts=[],
    )
    with pytest.raises(pytest.fail.Exception) as exc_info:
        evallab_assert_invariants(bad_ansi)
    assert "\x1b" not in str(exc_info.value)


@pytest.mark.evallab
def test_pytest_plugin_assert_invariants(evallab_assert_invariants) -> None:
    good = EvalRecord(
        case_id="inv-ok",
        passed=True,
        output_text='{"service": "checkout-api"}',
        require_valid_json=True,
        expected_json_keys=["service"],
        cited_receipt_ids=["r1"],
        receipts=[ToolReceipt(receipt_id="r1", tool_name="query_logs", ok=True)],
    )
    res = evallab_assert_invariants(good)
    assert res.passed is True

    bad = EvalRecord(
        case_id="inv-bad",
        passed=True,
        cited_receipt_ids=["r_fake"],
        receipts=[ToolReceipt(receipt_id="r1", tool_name="query_logs", ok=True)],
    )
    with pytest.raises(pytest.fail.Exception) as exc_info:
        evallab_assert_invariants(bad)
    assert "ungrounded_receipt:r_fake" in str(exc_info.value)


def test_pytest_plugin_cli_options_and_report_dir(tmp_path: Path) -> None:
    test_file = tmp_path / "test_sample_gate.py"
    report_dir = tmp_path / "out_reports"
    test_file.write_text(
        "from evallab import CalibrationSample, EvalRecord, GateConfig\n"
        "def test_latency_and_delta_override(evallab_gate, evallab_calibrate):\n"
        "    base = [EvalRecord(case_id=f'c{i}', group_id=f'g{i}', passed=True, latency_ms=1000.0) for i in range(5)]\n"
        "    cand = [EvalRecord(case_id=f'c{i}', group_id=f'g{i}', passed=True, latency_ms=1600.0) for i in range(5)]\n"
        "    samples = [CalibrationSample(case_id=f's{i}', human_pass=(i < 3), judge_pass=(i < 3)) for i in range(6)]\n"
        "    evallab_calibrate.assert_calibrated(samples, name='cal_check')\n"
        "    evallab_gate.assert_ship(base, cand, GateConfig(bootstrap_samples=200), name='lat_check')\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(test_file),
            f"--evallab-report-dir={report_dir}",
            "--evallab-max-latency-ratio=0.25",
            "--evallab-min-delta=0.10",
            "--evallab-seed=99",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "evallab summary" in proc.stdout
    assert "gate [lat_check]: HOLD" in proc.stdout
    assert "calibrate [cal_check]: CALIBRATED" in proc.stdout
    assert "Mean latency increased by 60.0%" in proc.stdout
    assert "min_delta (+0.100)" in proc.stdout
    assert (report_dir / "lat_check_gate.html").is_file()
    assert (report_dir / "lat_check_gate.json").is_file()
    assert (report_dir / "cal_check_calibration.html").is_file()
    assert (report_dir / "cal_check_calibration.json").is_file()
