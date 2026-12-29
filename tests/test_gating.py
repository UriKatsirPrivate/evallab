from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from evallab import EvalRecord, GateConfig, ToolReceipt, evaluate_record, gate
from evallab.gating import exact_mcnemar_p_value


def test_execution_receipt_veto_blocks_passed_claim() -> None:
    rec = EvalRecord(
        case_id="c1",
        passed=True,
        cited_receipt_ids=["r-fake"],
        receipts=[ToolReceipt(receipt_id="r-real", tool_name="query_logs", ok=True)],
    )
    res = evaluate_record(rec)
    assert res.passed is False
    assert res.receipt_vetoed is True
    assert "ungrounded_receipt:r-fake" in res.violations


def test_deterministic_invariants_strict_conjunction() -> None:
    rec = EvalRecord(
        case_id="c2",
        passed=True,
        output_text="not valid json",
        require_valid_json=True,
        required_tools=["query_logs"],
        forbidden_tools=["delete_pod"],
        receipts=[ToolReceipt(receipt_id="r1", tool_name="delete_pod", ok=True)],
    )
    res = evaluate_record(rec)
    assert res.passed is False
    assert "invalid_json_output" in res.violations
    assert "missing_required_tool:query_logs" in res.violations
    assert "called_forbidden_tool:delete_pod" in res.violations


def test_exact_mcnemar_symmetry_known_value_and_large_n() -> None:
    assert exact_mcnemar_p_value(0, 0) == 1.0
    assert exact_mcnemar_p_value(8, 0) == pytest.approx(2 * (1 / 256))
    assert exact_mcnemar_p_value(0, 8) == exact_mcnemar_p_value(8, 0)

    # n >= 1024 previously raised OverflowError in int / (2**n)
    p_equal = exact_mcnemar_p_value(600, 600)
    assert math.isfinite(p_equal) and p_equal == pytest.approx(1.0)
    p_skewed = exact_mcnemar_p_value(700, 500)
    assert math.isfinite(p_skewed) and 0.0 <= p_skewed < 1e-6


def test_gate_even_repeat_mcnemar_is_symmetric() -> None:
    # 2/2 -> 1/2 vs 0/2 -> 1/2: exact 50/50 ties must not skew McNemar asymmetrically
    base_reg = [
        EvalRecord(case_id="c1", run_index=0, passed=True),
        EvalRecord(case_id="c1", run_index=1, passed=True),
    ]
    cand_tie = [
        EvalRecord(case_id="c1", run_index=0, passed=True),
        EvalRecord(case_id="c1", run_index=1, passed=False),
    ]
    rep_reg = gate(base_reg, cand_tie, GateConfig(bootstrap_samples=200))
    assert rep_reg.mcnemar_b_improved == 0
    assert rep_reg.mcnemar_c_regressed == 0
    assert rep_reg.cases[0].direction == "regressed"

    base_imp = [
        EvalRecord(case_id="c1", run_index=0, passed=False),
        EvalRecord(case_id="c1", run_index=1, passed=False),
    ]
    rep_imp = gate(base_imp, cand_tie, GateConfig(bootstrap_samples=200))
    assert rep_imp.mcnemar_b_improved == 0
    assert rep_imp.mcnemar_c_regressed == 0
    assert rep_imp.cases[0].direction == "improved"

    # Full flips (0/2 -> 2/2 and 2/2 -> 0/2) still count in McNemar
    rep_full_imp = gate(base_imp, base_reg, GateConfig(bootstrap_samples=200))
    assert rep_full_imp.mcnemar_b_improved == 1
    assert rep_full_imp.mcnemar_c_regressed == 0


def test_gate_suite_pass_rate_uses_unrounded_case_rates() -> None:
    # 3 repeats per case: 1/3 -> 2/3 across 9 cases has exact delta +1/3
    base = [
        EvalRecord(case_id=f"c{i}", group_id=f"g{i}", run_index=r, passed=(r == 0))
        for i in range(9)
        for r in range(3)
    ]
    cand = [
        EvalRecord(case_id=f"c{i}", group_id=f"g{i}", run_index=r, passed=(r < 2))
        for i in range(9)
        for r in range(3)
    ]
    rep = gate(base, cand, GateConfig(bootstrap_samples=200))
    assert rep.delta_pass_rate == pytest.approx(round(1 / 3, 4))
    assert rep.ci_low == pytest.approx(round(1 / 3, 4))
    assert rep.ci_high == pytest.approx(round(1 / 3, 4))


def test_gate_ships_on_clean_improvement() -> None:
    base = [
        EvalRecord(case_id=f"c{i}", group_id=f"g{i}", passed=(i < 6), cost_usd=0.01)
        for i in range(10)
    ]
    cand = [
        EvalRecord(case_id=f"c{i}", group_id=f"g{i}", passed=(i < 9), cost_usd=0.01)
        for i in range(10)
    ]
    report = gate(base, cand, GateConfig(bootstrap_samples=500, seed=7))
    assert report.verdict == "SHIP"
    assert report.delta_pass_rate == pytest.approx(0.3)
    assert report.mcnemar_b_improved == 3
    assert report.mcnemar_c_regressed == 0


def test_gate_holds_on_receipt_veto_even_if_mean_improves() -> None:
    base = [EvalRecord(case_id=f"c{i}", passed=(i < 5)) for i in range(10)]
    cand = [
        EvalRecord(
            case_id=f"c{i}",
            passed=True,
            cited_receipt_ids=["missing"] if i == 0 else [],
            receipts=[],
        )
        for i in range(10)
    ]
    report = gate(base, cand, GateConfig(bootstrap_samples=500))
    assert report.verdict == "HOLD"
    assert report.candidate_receipt_vetoes == 1
    assert report.candidate_hard_invariant_failures == 1


def test_gate_thresholds_min_delta_ci_low_mcnemar_and_cost() -> None:
    # 1. min_delta HOLD
    base_same = [EvalRecord(case_id=f"c{i}", passed=True) for i in range(6)]
    cand_same = [EvalRecord(case_id=f"c{i}", passed=True) for i in range(6)]
    rep_delta = gate(base_same, cand_same, GateConfig(min_delta=0.05, bootstrap_samples=200))
    assert rep_delta.verdict == "HOLD"
    assert any("min_delta" in r for r in rep_delta.reasons)

    # 2. max_regression_ci_low HOLD with mixed case deltas
    base_mix = [EvalRecord(case_id=f"c{i}", group_id=f"g{i}", passed=(i < 5)) for i in range(10)]
    cand_mix = [EvalRecord(case_id=f"c{i}", group_id=f"g{i}", passed=(i >= 4)) for i in range(10)]
    rep_ci = gate(
        base_mix,
        cand_mix,
        GateConfig(min_delta=-1.0, max_regression_ci_low=-0.01, bootstrap_samples=500, seed=42),
    )
    assert rep_ci.verdict == "HOLD"
    assert any("Clustered bootstrap CI lower bound" in r for r in rep_ci.reasons)

    # 3. Exact McNemar net regression HOLD
    base_mcn = [EvalRecord(case_id=f"c{i}", group_id=f"g{i}", passed=True) for i in range(10)]
    cand_mcn = [EvalRecord(case_id=f"c{i}", group_id=f"g{i}", passed=(i < 2)) for i in range(10)]
    rep_mcn = gate(
        base_mcn,
        cand_mcn,
        GateConfig(min_delta=-1.0, max_regression_ci_low=-1.0, bootstrap_samples=200),
    )
    assert rep_mcn.verdict == "HOLD"
    assert any("Exact McNemar" in r for r in rep_mcn.reasons)

    # 4. max_cost_increase_ratio HOLD
    base_cost = [EvalRecord(case_id=f"c{i}", passed=True, cost_usd=0.01) for i in range(4)]
    cand_cost = [EvalRecord(case_id=f"c{i}", passed=True, cost_usd=0.02) for i in range(4)]
    rep_cost = gate(
        base_cost,
        cand_cost,
        GateConfig(max_cost_increase_ratio=0.25, bootstrap_samples=200),
    )
    assert rep_cost.verdict == "HOLD"
    assert any("Mean cost increased" in r for r in rep_cost.reasons)


def test_gate_overlap_toggles_zero_baselines_and_clustering() -> None:
    # Zero overlapping case_ids raises ValueError
    with pytest.raises(ValueError, match="No overlapping case_id"):
        gate(
            [EvalRecord(case_id="a", passed=True)],
            [EvalRecord(case_id="b", passed=True)],
        )

    # Non-overlapping cases are ignored
    rep_overlap = gate(
        [EvalRecord(case_id="c1", passed=True), EvalRecord(case_id="only_base", passed=False)],
        [EvalRecord(case_id="c1", passed=True), EvalRecord(case_id="only_cand", passed=False)],
        GateConfig(bootstrap_samples=200),
    )
    assert rep_overlap.case_count == 1
    assert rep_overlap.verdict == "SHIP"

    # strict_conjunction=False and require_receipt_grounding=False
    base_t = [EvalRecord(case_id="c1", passed=True)]
    cand_t = [
        EvalRecord(
            case_id="c1",
            passed=True,
            output_text="not json",
            require_valid_json=True,
            cited_receipt_ids=["r_fake"],
            receipts=[],
            cost_usd=0.05,
            latency_ms=100.0,
        )
    ]
    base_zero = [EvalRecord(case_id="c1", passed=True, cost_usd=0.0, latency_ms=0.0)]
    rep_relaxed = gate(
        base_zero,
        cand_t,
        GateConfig(
            strict_conjunction=False,
            require_receipt_grounding=False,
            max_hard_invariant_failures=5,
            max_cost_increase_ratio=0.1,
            max_latency_increase_ratio=0.1,
            bootstrap_samples=200,
        ),
    )
    assert rep_relaxed.verdict == "SHIP"
    assert rep_relaxed.candidate_pass_rate == 1.0
    assert rep_relaxed.latency_delta_ratio is None

    # Clustered vs unclustered bootstrap CI width
    base_cl = [
        EvalRecord(case_id=f"c{i}", group_id=f"g{i // 5}", passed=(i < 10))
        for i in range(20)
    ]
    cand_cl = [
        EvalRecord(case_id=f"c{i}", group_id=f"g{i // 5}", passed=(i < 15 if i < 10 else i >= 15))
        for i in range(20)
    ]
    base_uncl = [r.model_copy(update={"group_id": r.case_id}) for r in base_cl]
    cand_uncl = [r.model_copy(update={"group_id": r.case_id}) for r in cand_cl]
    rep_cl = gate(base_cl, cand_cl, GateConfig(bootstrap_samples=1000, seed=42))
    rep_uncl = gate(base_uncl, cand_uncl, GateConfig(bootstrap_samples=1000, seed=42))
    assert rep_cl.cluster_count == 4
    assert rep_uncl.cluster_count == 20
    assert (rep_cl.ci_high - rep_cl.ci_low) > (rep_uncl.ci_high - rep_uncl.ci_low)


def test_gate_config_validates_delta_and_ci_bounds() -> None:
    with pytest.raises(ValidationError):
        GateConfig(min_delta=5.0)
    with pytest.raises(ValidationError):
        GateConfig(max_regression_ci_low=-1.5)


def test_gate_tracks_pass_at_k_and_pass_all_k() -> None:
    base = [
        EvalRecord(case_id="c1", run_index=0, passed=True),
        EvalRecord(case_id="c1", run_index=1, passed=False),
    ]
    cand = [
        EvalRecord(case_id="c1", run_index=0, passed=True),
        EvalRecord(case_id="c1", run_index=1, passed=True),
    ]
    report = gate(base, cand, GateConfig(bootstrap_samples=200))
    assert report.baseline_pass_at_k == 1.0
    assert report.baseline_pass_all_k == 0.0
    assert report.candidate_pass_all_k == 1.0


def test_gate_tracks_and_enforces_latency_regressions() -> None:
    base = [
        EvalRecord(case_id=f"c{i}", group_id=f"g{i}", passed=True, latency_ms=1000.0 + i * 100.0)
        for i in range(5)
    ]
    cand = [
        EvalRecord(case_id=f"c{i}", group_id=f"g{i}", passed=True, latency_ms=2000.0 + i * 200.0)
        for i in range(5)
    ]
    report_unbounded = gate(base, cand, GateConfig(bootstrap_samples=200))
    assert report_unbounded.verdict == "SHIP"
    assert report_unbounded.baseline_mean_latency_ms == pytest.approx(1200.0)
    assert report_unbounded.candidate_mean_latency_ms == pytest.approx(2400.0)
    assert report_unbounded.latency_delta_ms == pytest.approx(1200.0)
    assert report_unbounded.latency_delta_ratio == pytest.approx(1.0)
    assert report_unbounded.candidate_p95_latency_ms == pytest.approx(2760.0)
    assert report_unbounded.cases[0].baseline_mean_latency_ms == pytest.approx(1000.0)
    assert report_unbounded.cases[0].candidate_mean_latency_ms == pytest.approx(2000.0)

    report_ratio_hold = gate(
        base, cand, GateConfig(bootstrap_samples=200, max_latency_increase_ratio=0.25)
    )
    assert report_ratio_hold.verdict == "HOLD"
    assert any("Mean latency increased" in r for r in report_ratio_hold.reasons)

    report_p95_hold = gate(
        base, cand, GateConfig(bootstrap_samples=200, max_p95_latency_ms=2500.0)
    )
    assert report_p95_hold.verdict == "HOLD"
    assert any("p95 latency" in r for r in report_p95_hold.reasons)
