from __future__ import annotations

import pytest

from evallab import (
    CalibrationConfig,
    CalibrationSample,
    PairwiseFlipSample,
    calibrate,
)
from evallab.calibration import cohens_kappa, rogan_gladen_adjusted_rate
from evallab.judges import MockJudge


def test_cohens_kappa_perfect_and_chance() -> None:
    assert cohens_kappa(10, 0, 10, 0) == pytest.approx(1.0)
    assert cohens_kappa(5, 5, 5, 5) == pytest.approx(0.0)


def test_rogan_gladen_handles_uncalibratable_judge() -> None:
    assert rogan_gladen_adjusted_rate(0.5, tpr=0.5, tnr=0.5) is None
    assert rogan_gladen_adjusted_rate(0.65, tpr=0.9, tnr=0.7) == pytest.approx(
        (0.65 + 0.7 - 1.0) / (0.9 + 0.7 - 1.0)
    )


def test_calibrate_flags_verbosity_and_position_bias() -> None:
    samples = [
        CalibrationSample(case_id="1", human_pass=True, judge_pass=True, judge_probability=0.9, output_tokens=200),
        CalibrationSample(case_id="2", human_pass=True, judge_pass=True, judge_probability=0.9, output_tokens=180),
        CalibrationSample(case_id="3", human_pass=False, judge_pass=True, judge_probability=0.85, output_tokens=500),
        CalibrationSample(case_id="4", human_pass=False, judge_pass=False, judge_probability=0.1, output_tokens=100),
    ]
    flips = [
        PairwiseFlipSample(case_id="p1", winner_ab="A", winner_ba="B"),
        PairwiseFlipSample(case_id="p2", winner_ab="A", winner_ba="A"),
    ]
    report = calibrate(samples, pairwise_flips=flips, config=CalibrationConfig())
    assert report.calibrated is False
    assert report.fpr == pytest.approx(0.5)
    assert report.position_flip_rate == pytest.approx(0.5)
    assert report.verbosity_bias_ratio == pytest.approx(5.0)
    assert report.ece is not None


def test_mock_judge_protocol() -> None:
    judge = MockJudge(pass_substring="approved")
    v_ok = judge.score(prompt="check", output="Status: approved", rubric="must approve")
    v_no = judge.score(prompt="check", output="Status: denied", rubric="must approve")
    assert v_ok.passed is True
    assert v_no.passed is False
