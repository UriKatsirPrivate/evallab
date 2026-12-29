from __future__ import annotations

from pathlib import Path

import pytest

from evallab import CalibrationSample, EvalRecord, calibrate, gate
from evallab.io import load_yaml_config
from evallab.report import render_calibration_html, render_gate_html
from evallab.schemas import GateConfig


def test_html_reports_escape_xss_payloads() -> None:
    xss = "<script>alert('xss')</script>"
    base = [EvalRecord(case_id=xss, group_id=xss, passed=True)]
    cand = [
        EvalRecord(
            case_id=xss,
            group_id=xss,
            passed=True,
            cited_receipt_ids=[xss],
        )
    ]
    gate_html = render_gate_html(gate(base, cand))
    assert "<script>" not in gate_html
    assert "&lt;script&gt;" in gate_html
    assert "Content-Security-Policy" in gate_html

    cal_html = render_calibration_html(
        calibrate(
            [
                CalibrationSample(
                    case_id=xss,
                    human_pass=True,
                    judge_pass=True,
                    judge_model=xss,
                )
            ]
        )
    )
    assert "<script>" not in cal_html
    assert "&lt;script&gt;" in cal_html


def test_yaml_loader_rejects_unsafe_python_tags(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("seed: !!python/object/apply:os.system ['echo pwned']\n", encoding="utf-8")
    with pytest.raises(Exception):
        load_yaml_config(bad_yaml, GateConfig)
