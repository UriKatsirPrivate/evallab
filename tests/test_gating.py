from __future__ import annotations

import pytest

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


def test_exact_mcnemar_symmetry_and_known_value() -> None:
    assert exact_mcnemar_p_value(0, 0) == 1.0
    assert exact_mcnemar_p_value(8, 0) == pytest.approx(2 * (1 / 256))
    assert exact_mcnemar_p_value(0, 8) == exact_mcnemar_p_value(8, 0)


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
