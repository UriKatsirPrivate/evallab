from __future__ import annotations

import pytest

from evallab import (
    CalibrationConfig,
    CalibrationSample,
    PairwiseFlipSample,
    calibrate,
)
from evallab.calibration import (
    cohens_kappa,
    expected_calibration_error,
    rogan_gladen_adjusted_rate,
)
from evallab.judges import MockJudge


def test_cohens_kappa_perfect_chance_and_degenerate() -> None:
    assert cohens_kappa(10, 0, 10, 0) == pytest.approx(1.0)
    assert cohens_kappa(5, 5, 5, 5) == pytest.approx(0.0)
    assert cohens_kappa(0, 0, 0, 0) == 0.0
    assert cohens_kappa(10, 0, 0, 0) == 1.0
    assert cohens_kappa(0, 0, 10, 0) == 1.0


def test_rogan_gladen_uncalibratable_and_clamping() -> None:
    assert rogan_gladen_adjusted_rate(0.5, tpr=0.5, tnr=0.5) is None
    assert rogan_gladen_adjusted_rate(0.65, tpr=0.9, tnr=0.7) == pytest.approx(
        (0.65 + 0.7 - 1.0) / (0.9 + 0.7 - 1.0)
    )
    # Boundary clamping to [0.0, 1.0]
    assert rogan_gladen_adjusted_rate(0.05, tpr=0.9, tnr=0.8) == 0.0
    assert rogan_gladen_adjusted_rate(0.95, tpr=0.8, tnr=0.9) == 1.0


def test_expected_calibration_error_edges_and_exact_value() -> None:
    assert expected_calibration_error([]) is None
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([(0.5, True)], n_bins=0)
    with pytest.raises(ValueError, match="finite"):
        expected_calibration_error([(float("nan"), True)])
    with pytest.raises(ValueError, match="finite"):
        expected_calibration_error([(float("inf"), True)])
    # Boundary 0.0 and 1.0 land in valid bins without IndexError
    assert expected_calibration_error([(0.0, False), (1.0, True)], n_bins=10) == pytest.approx(0.0)
    # Exact calculation: bin 8 has (0.85, True) and (0.85, False) -> avg_conf=0.85, avg_acc=0.5 -> |0.5-0.85|=0.35
    assert expected_calibration_error([(0.85, True), (0.85, False)], n_bins=10) == pytest.approx(0.35)


def test_calibrate_passes_and_validates_empty_and_individual_failures() -> None:
    with pytest.raises(ValueError, match="at least one"):
        calibrate([])

    # Calibrated=True path with ties in pairwise flips (ties stay in denominator, not counted as flips)
    good = [
        CalibrationSample(
            case_id=f"c{i}",
            human_pass=(i < 5),
            judge_pass=(i < 5),
            judge_probability=0.95 if i < 5 else 0.05,
            judge_model="gemini-decision-2",
        )
        for i in range(10)
    ]
    flips_with_ties = [
        PairwiseFlipSample(case_id="p1", winner_ab="A", winner_ba="A"),
        PairwiseFlipSample(case_id="p2", winner_ab="A", winner_ba="tie"),
        PairwiseFlipSample(case_id="p3", winner_ab="tie", winner_ba="B"),
        PairwiseFlipSample(case_id="p4", winner_ab="tie", winner_ba="tie"),
    ]
    ok_report = calibrate(good, pairwise_flips=flips_with_ties, config=CalibrationConfig())
    assert ok_report.calibrated is True
    assert ok_report.position_probe_count == 4
    assert ok_report.position_flip_rate == 0.0

    # Fail solely on FNR (with relaxed min_kappa)
    fnr_samples = [
        CalibrationSample(case_id="1", human_pass=True, judge_pass=True),
        CalibrationSample(case_id="2", human_pass=True, judge_pass=False),
        CalibrationSample(case_id="3", human_pass=False, judge_pass=False),
        CalibrationSample(case_id="4", human_pass=False, judge_pass=False),
    ]
    fnr_report = calibrate(fnr_samples, config=CalibrationConfig(min_kappa=0.0, max_fnr=0.20))
    assert fnr_report.calibrated is False
    assert len(fnr_report.reasons) == 1
    assert "False-negative rate" in fnr_report.reasons[0]

    # Fail solely on kappa (with relaxed FPR/FNR)
    kappa_report = calibrate(
        fnr_samples, config=CalibrationConfig(min_kappa=0.80, max_fpr=1.0, max_fnr=1.0)
    )
    assert kappa_report.calibrated is False
    assert len(kappa_report.reasons) == 1
    assert "Cohen's kappa" in kappa_report.reasons[0]

    # Single-class absent ground truth: TPR defaults to 1.0 when all human_pass=False
    all_neg = [
        CalibrationSample(case_id=f"n{i}", human_pass=False, judge_pass=False)
        for i in range(4)
    ]
    neg_report = calibrate(all_neg)
    assert neg_report.tpr == 1.0
    assert neg_report.fnr == 0.0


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


def test_mock_judge_score_and_compare_branches() -> None:
    judge = MockJudge(pass_substring="approved")
    v_ok = judge.score(prompt="check", output="Status: approved", rubric="must approve")
    v_no = judge.score(prompt="check", output="Status: denied", rubric="must approve")
    assert v_ok.passed is True
    assert v_no.passed is False

    # Default compare() branches: A-only match, B-only match, length tie-breaker, exact tie
    assert judge.compare(prompt="p", response_a="approved", response_b="denied", rubric="r").winner == "A"
    assert judge.compare(prompt="p", response_a="denied", response_b="approved", rubric="r").winner == "B"
    assert judge.compare(prompt="p", response_a="approved longer", response_b="approved", rubric="r").winner == "A"
    assert judge.compare(prompt="p", response_a="approved", response_b="approved longer", rubric="r").winner == "B"
    assert judge.compare(prompt="p", response_a="same", response_b="same", rubric="r").winner == "tie"
