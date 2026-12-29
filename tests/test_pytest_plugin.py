from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from evallab import CalibrationSample, EvalRecord, GateConfig, ToolReceipt
from evallab.pytest_plugin import EvalLabCalibrateHelper, EvalLabGateHelper

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.evallab
def test_pytest_plugin_gate_ships_and_holds(evallab_gate: EvalLabGateHelper) -> None:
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

    with pytest.raises(pytest.fail.Exception) as exc_info:
        evallab_gate.assert_ship(
            EXAMPLES / "baseline.jsonl",
            EXAMPLES / "candidate.jsonl",
            name="example_veto",
        )
    assert "HOLD" in str(exc_info.value)
    assert "ungrounded_receipt:r_fabricated" in str(exc_info.value)


@pytest.mark.evallab
def test_pytest_plugin_calibrate_pass_and_fail(evallab_calibrate: EvalLabCalibrateHelper) -> None:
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
    rep = evallab_calibrate.assert_calibrated(good_samples, name="good_judge")
    assert rep.calibrated is True

    with pytest.raises(pytest.fail.Exception) as exc_info:
        evallab_calibrate.assert_calibrated(
            EXAMPLES / "judge_calibration.jsonl",
            name="bad_judge",
        )
    assert "UNCALIBRATED" in str(exc_info.value)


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
        "from evallab import EvalRecord, GateConfig\n"
        "def test_latency_override(evallab_gate):\n"
        "    base = [EvalRecord(case_id=f'c{i}', group_id=f'g{i}', passed=True, latency_ms=1000.0) for i in range(5)]\n"
        "    cand = [EvalRecord(case_id=f'c{i}', group_id=f'g{i}', passed=True, latency_ms=1600.0) for i in range(5)]\n"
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
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "evallab summary" in proc.stdout
    assert "gate [lat_check]: HOLD" in proc.stdout
    assert "Mean latency increased by 60.0%" in proc.stdout
    assert (report_dir / "lat_check_gate.html").is_file()
    assert (report_dir / "lat_check_gate.json").is_file()
