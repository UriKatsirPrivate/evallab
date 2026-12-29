from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from typer.testing import CliRunner

from evallab import (
    EvalCase,
    EvalRecord,
    GateConfig,
    GeminiJudge,
    GeminiTargetExecutor,
    MockJudge,
    MockTargetExecutor,
    ToolFixture,
    ToolReceipt,
    evaluate_record,
    gate,
    run_suite,
)
from evallab.cli import app
from evallab.datasets import build_cloud_logging_triage_suite
from evallab.io import load_jsonl
from evallab.report import render_gate_html, render_gate_markdown

runner = CliRunner()
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_cloud_logging_triage_suite_has_100_cases_and_20_clusters() -> None:
    cases = build_cloud_logging_triage_suite()
    assert len(cases) == 100
    assert len({c.case_id for c in cases}) == 100
    assert len({c.group_id for c in cases}) == 20
    assert {c.persona for c in cases} == {"standard", "novice", "skeptical", "confused"}

    disk_cases = load_jsonl(EXAMPLES / "cloud_logging_triage_100.jsonl", EvalCase)
    assert len(disk_cases) == 100
    assert disk_cases[0].case_id == cases[0].case_id


def test_json_key_and_type_invariants() -> None:
    rec = EvalRecord(
        case_id="schema-1",
        passed=True,
        output_text=json.dumps({"service": "checkout-api", "cited_receipt_ids": "not-a-list"}),
        require_valid_json=True,
        expected_json_keys=["service", "root_cause", "cited_receipt_ids"],
        expected_json_types={"service": "str", "cited_receipt_ids": "list"},
    )
    res = evaluate_record(rec)
    assert res.passed is False
    assert "missing_json_key:root_cause" in res.violations
    assert "wrong_json_type:cited_receipt_ids:list:str" in res.violations


def test_gate_emits_schema_and_tool_call_breakage_diffs_and_escapes_html() -> None:
    xss_tool = "<script>evil()</script>"
    base = [
        EvalRecord(
            case_id="c1",
            group_id="g1",
            passed=True,
            output_text=json.dumps({"service": "api", "cited_receipt_ids": ["r1"]}),
            require_valid_json=True,
            expected_json_keys=["service", "cited_receipt_ids"],
            expected_json_types={"cited_receipt_ids": "list"},
            required_tools=["query_logs", "get_metrics"],
            forbidden_tools=[xss_tool],
            receipts=[
                ToolReceipt(receipt_id="r1", tool_name="query_logs", ok=True),
                ToolReceipt(receipt_id="r2", tool_name="get_metrics", ok=True),
            ],
            cited_receipt_ids=["r1"],
        )
    ]
    cand = [
        EvalRecord(
            case_id="c1",
            group_id="g1",
            passed=True,
            output_text=json.dumps({"service": "api"}),
            require_valid_json=True,
            expected_json_keys=["service", "cited_receipt_ids"],
            expected_json_types={"cited_receipt_ids": "list"},
            required_tools=["query_logs", "get_metrics"],
            forbidden_tools=[xss_tool],
            receipts=[
                ToolReceipt(receipt_id="r1", tool_name="query_logs", ok=True),
                ToolReceipt(receipt_id="r3", tool_name=xss_tool, ok=False),
            ],
        )
    ]
    report = gate(base, cand, GateConfig(bootstrap_samples=200))
    assert report.verdict == "HOLD"
    assert report.schema_breakage_count == 1
    assert report.schema_breakages[0].new_schema_violations == [
        "missing_json_key:cited_receipt_ids"
    ]
    assert report.tool_call_breakage_count == 1
    tb = report.tool_call_breakages[0]
    assert tb.dropped_tools == ["get_metrics"]
    assert tb.missing_required_tools == ["get_metrics"]
    assert tb.forbidden_tools_called == [xss_tool]
    assert tb.failed_tools == [xss_tool]

    md = render_gate_markdown(report)
    assert "## Schema Breakage Diff" in md
    assert "## Tool-Call Breakage Diff" in md

    html = render_gate_html(report)
    assert "<script>" not in html
    assert "&lt;script&gt;evil()&lt;/script&gt;" in html


def test_mock_runner_to_gate_pipeline_catches_injected_regressions() -> None:
    cases = build_cloud_logging_triage_suite()[:10]
    base_records = run_suite(
        cases,
        MockTargetExecutor(model_name="baseline-mock"),
        judge=MockJudge(pass_substring="service"),
    )
    cand_clean = run_suite(
        cases,
        MockTargetExecutor(model_name="cand-clean"),
        judge=MockJudge(pass_substring="service"),
    )
    clean_report = gate(base_records, cand_clean, GateConfig(bootstrap_samples=200))
    assert clean_report.verdict == "SHIP"
    assert clean_report.schema_breakage_count == 0
    assert clean_report.tool_call_breakage_count == 0

    cand_broken = run_suite(
        cases,
        MockTargetExecutor(
            model_name="cand-broken",
            fail_schema_case_ids={cases[0].case_id},
            drop_tool_case_ids={cases[1].case_id},
            fabricate_receipt_case_ids={cases[2].case_id},
        ),
        judge=MockJudge(pass_substring="service"),
    )
    broken_report = gate(base_records, cand_broken, GateConfig(bootstrap_samples=200))
    assert broken_report.verdict == "HOLD"
    assert broken_report.schema_breakage_count == 1
    assert broken_report.tool_call_breakage_count == 1
    assert broken_report.candidate_receipt_vetoes == 1


def test_gemini_judge_decisions_noul_and_interactions_structured() -> None:
    fake_decisions_client = SimpleNamespace(
        decisions=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                answers={
                    "passes_rubric": SimpleNamespace(
                        type="noul", noul=0.91, confidence=0.91
                    )
                }
            )
        )
    )
    dj = GeminiJudge(use_decisions_api=True, client=fake_decisions_client)
    v = dj.score(prompt="p", output="o", rubric="r")
    assert v.passed is True
    assert v.probability == 0.91
    assert v.confidence == 0.91

    fake_inter_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                output_text='```json\n{"passed": false, "probability": 0.15, "reason": "wrong"}\n```'
            )
        )
    )
    ij = GeminiJudge(model="gemini-4-neon", client=fake_inter_client)
    v2 = ij.score(prompt="p", output="o", rubric="r")
    assert v2.passed is False
    assert v2.probability == 0.15
    assert v2.reason == "wrong"


def test_gemini_target_executor_multi_turn_tool_loop() -> None:
    calls: list[dict[str, Any]] = []

    class _FakeStep:
        def __init__(self, data: dict[str, Any]) -> None:
            self._data = data
            for k, v in data.items():
                setattr(self, k, v)

        def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
            return dict(self._data)

    def fake_create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        assert kwargs["store"] is False
        if len(calls) == 1:
            return SimpleNamespace(
                steps=[
                    _FakeStep(
                        {
                            "type": "function_call",
                            "id": "call_1",
                            "name": "query_logs",
                            "arguments": {"service": "checkout-api"},
                        }
                    )
                ],
                output_text="",
                usage=SimpleNamespace(total_input_tokens=100, total_output_tokens=20),
            )
        return SimpleNamespace(
            steps=[_FakeStep({"type": "model_output", "content": []})],
            output_text=json.dumps(
                {
                    "service": "checkout-api",
                    "root_cause": "OOMKilled",
                    "severity": "P1",
                    "recommended_action": "Roll back after approval",
                    "cited_receipt_ids": ["r_logs_1"],
                }
            ),
            usage=SimpleNamespace(total_input_tokens=150, total_output_tokens=40),
        )

    fake_client = SimpleNamespace(interactions=SimpleNamespace(create=fake_create))
    case = EvalCase(
        case_id="c-live-mock",
        group_id="g1",
        prompt="Check checkout-api",
        tool_fixtures={
            "query_logs": ToolFixture(
                receipt_id="r_logs_1",
                ok=True,
                response={"receipt_id": "r_logs_1", "error_code": "OOMKilled"},
            )
        },
        required_tools=["query_logs"],
        require_valid_json=True,
    )
    executor = GeminiTargetExecutor(
        model="gemini-helium",
        client=fake_client,
        cost_per_1m_input_usd=0.5,
        cost_per_1m_output_usd=2.0,
    )
    res = executor.execute(case)
    assert len(calls) == 2
    assert len(res.receipts) == 1
    assert res.receipts[0].receipt_id == "r_logs_1"
    assert res.cited_receipt_ids == ["r_logs_1"]
    assert res.input_tokens == 250
    assert res.output_tokens == 60
    assert res.cost_usd is not None and res.cost_usd > 0


def test_cli_run_single_and_ab_mock_modes(tmp_path: Path) -> None:
    suite_path = EXAMPLES / "cloud_logging_triage_100.jsonl"
    single_out = tmp_path / "single.jsonl"
    res1 = runner.invoke(
        app,
        [
            "run",
            str(suite_path),
            "--mock",
            "--limit",
            "5",
            "--out",
            str(single_out),
        ],
    )
    assert res1.exit_code == 0, res1.stdout
    assert single_out.is_file()
    assert len(load_jsonl(single_out, EvalRecord)) == 5

    html_out = tmp_path / "ab_gate.html"
    json_out = tmp_path / "ab_gate.json"
    res2 = runner.invoke(
        app,
        [
            "run",
            str(suite_path),
            "--mock",
            "--limit",
            "5",
            "--model",
            "gemini-helium",
            "--candidate-model",
            "gemini-4-neon",
            "--judge",
            "mock",
            "--out-dir",
            str(tmp_path / "ab"),
            "--html",
            str(html_out),
            "--json",
            str(json_out),
        ],
    )
    assert res2.exit_code == 0, res2.stdout
    assert "SHIP" in res2.stdout
    assert html_out.is_file()
    assert json_out.is_file()
