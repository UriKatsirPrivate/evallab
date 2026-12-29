from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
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
from evallab.datasets import build_cloud_logging_triage_suite, write_cloud_logging_triage_suite
from evallab.io import load_jsonl
from evallab.judges import _retry_transient
from evallab.report import render_gate_html, render_gate_markdown


def test_cloud_logging_triage_suite_has_100_cases_and_20_clusters(
    examples_dir: Path, tmp_path: Path
) -> None:
    cases = build_cloud_logging_triage_suite()
    assert len(cases) == 100
    assert len({c.case_id for c in cases}) == 100
    assert len({c.group_id for c in cases}) == 20
    assert {c.persona for c in cases} == {"standard", "novice", "skeptical", "confused"}

    disk_cases = load_jsonl(examples_dir / "cloud_logging_triage_100.jsonl", EvalCase)
    assert len(disk_cases) == 100
    assert disk_cases[0].case_id == cases[0].case_id

    out_path = tmp_path / "nested" / "suite.jsonl"
    written_count = write_cloud_logging_triage_suite(out_path)
    assert written_count == 100
    reloaded = load_jsonl(out_path, EvalCase)
    assert len(reloaded) == 100
    assert reloaded[0].case_id == cases[0].case_id

    # Verify inc-14 log message matches error_code NAT_PORT_EXHAUSTION
    inc14_c3 = next(c for c in cases if c.case_id == "inc-14-c3")
    assert "NAT_PORT_EXHAUSTION" in inc14_c3.tool_fixtures["query_logs"].response["message"]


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


@pytest.mark.parametrize(
    ("expected_type", "good_val", "bad_val"),
    [
        ("str", "ok", 123),
        ("int", 5, True),
        ("float", 1.5, True),
        ("number", 5, True),
        ("number", 1.5, "1.5"),
        ("bool", True, 1),
        ("list", [1, 2], {"a": 1}),
        ("dict", {"a": 1}, [1, 2]),
    ],
)
def test_evaluate_record_all_json_types_and_bool_rejection(
    expected_type: str, good_val: Any, bad_val: Any
) -> None:
    good = EvalRecord(
        case_id="t-good",
        passed=True,
        output_text=json.dumps({"val": good_val}),
        expected_json_types={"val": expected_type},  # type: ignore[dict-item]
    )
    assert evaluate_record(good).passed is True

    bad = EvalRecord(
        case_id="t-bad",
        passed=True,
        output_text=json.dumps({"val": bad_val}),
        expected_json_types={"val": expected_type},  # type: ignore[dict-item]
    )
    res = evaluate_record(bad)
    assert res.passed is False
    assert any(v.startswith(f"wrong_json_type:val:{expected_type}:") for v in res.violations)


def test_evaluate_record_substrings_non_object_ok_false_and_strict_toggle() -> None:
    # Non-object JSON when keys/types are expected
    non_obj = EvalRecord(
        case_id="non-obj",
        passed=True,
        output_text='["a", "b"]',
        expected_json_keys=["k"],
    )
    assert "json_output_not_object" in evaluate_record(non_obj).violations

    # Non-standard JSON constants (NaN, Infinity) rejected as invalid_json_output
    for bad_json in ('{"score": NaN}', '{"score": Infinity}', '{"score": -Infinity}'):
        nan_rec = EvalRecord(
            case_id="nan-json",
            passed=True,
            output_text=bad_json,
            require_valid_json=True,
            expected_json_types={"score": "float"},
        )
        assert "invalid_json_output" in evaluate_record(nan_rec).violations

    # Missing key declared only in expected_json_types + required/forbidden substrings
    sub_rec = EvalRecord(
        case_id="sub-1",
        passed=True,
        output_text=json.dumps({"msg": "FORBIDDEN_TOKEN"}),
        expected_json_types={"only_in_types": "int"},
        required_substrings=["MUST_HAVE"],
        forbidden_substrings=["FORBIDDEN_TOKEN"],
    )
    res_sub = evaluate_record(sub_rec)
    assert "missing_json_key:only_in_types" in res_sub.violations
    assert "missing_substring:MUST_HAVE" in res_sub.violations
    assert "forbidden_substring:FORBIDDEN_TOKEN" in res_sub.violations

    # strict_conjunction=False ignores non-receipt violations when base passed=True
    assert evaluate_record(sub_rec, strict_conjunction=False).passed is True

    # ok=False receipt: fails required_tools & cited_receipt_ids, still triggers forbidden_tools
    bad_receipt = EvalRecord(
        case_id="ok-false",
        passed=True,
        required_tools=["query_logs"],
        forbidden_tools=["delete_pod"],
        cited_receipt_ids=["r_fail"],
        receipts=[
            ToolReceipt(receipt_id="r_fail", tool_name="query_logs", ok=False),
            ToolReceipt(receipt_id="r_bad", tool_name="delete_pod", ok=False),
        ],
    )
    res_ok = evaluate_record(bad_receipt)
    assert res_ok.passed is False
    assert res_ok.receipt_vetoed is True
    assert "missing_required_tool:query_logs" in res_ok.violations
    assert "called_forbidden_tool:delete_pod" in res_ok.violations
    assert "ungrounded_receipt:r_fail" in res_ok.violations
    # Even with strict_conjunction=False, receipt veto still fails
    assert evaluate_record(bad_receipt, strict_conjunction=False).passed is False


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
    assert GeminiJudge().vertexai is True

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


@pytest.mark.parametrize("bad_prob", [float("nan"), float("inf"), float("-inf"), "not-a-number", True, None])
def test_gemini_judge_decisions_fails_closed_on_invalid_probability(bad_prob: Any) -> None:
    fake_client = SimpleNamespace(
        decisions=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                answers={"passes_rubric": SimpleNamespace(noul=bad_prob, confidence=float("nan"))}
            )
        )
    )
    verdict = GeminiJudge(use_decisions_api=True, client=fake_client).score(
        prompt="p", output="o", rubric="r"
    )
    assert verdict.passed is False
    assert verdict.probability == 0.0
    assert verdict.confidence is None
    assert "fail-closed" in verdict.reason


@pytest.mark.parametrize(
    ("raw_output", "expected_passed", "expected_prob"),
    [
        ("", False, 0.0),
        ("not json at all", False, 0.0),
        ("[]", False, 0.0),
        ("null", False, 0.0),
        ('"ok"', False, 0.0),
        ("123", False, 0.0),
        ('{"passed": "false", "probability": 0.9, "reason": "str bool"}', False, 0.9),
        ('{"passed": true, "probability": "NaN", "reason": "nan prob"}', True, None),
        ('{"passed": true, "probability": "bad", "reason": "str prob"}', True, None),
        ('{"passed": true, "probability": true, "reason": "bool prob"}', True, None),
    ],
)
def test_gemini_judge_interactions_score_handles_malformed_and_nan(
    raw_output: str, expected_passed: bool, expected_prob: float | None
) -> None:
    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(output_text=raw_output)
        )
    )
    verdict = GeminiJudge(model="gemini-helium", client=fake_client).score(
        prompt="p", output="o", rubric="r"
    )
    assert verdict.passed is expected_passed
    assert verdict.probability == expected_prob
    if verdict.probability is not None:
        assert math.isfinite(verdict.probability)


@pytest.mark.parametrize("raw_output", ["", "not-json", "[]", "null", '{"winner": "INVALID", "reason": "x"}'])
def test_gemini_judge_compare_fallbacks_to_tie(raw_output: str) -> None:
    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(output_text=raw_output)
        )
    )
    v = GeminiJudge(model="gemini-helium", client=fake_client).compare(
        prompt="p", response_a="a", response_b="b", rubric="r"
    )
    assert v.winner == "tie"
    assert v.confidence is None

    fake_dec = SimpleNamespace(
        decisions=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                answers={"winner": SimpleNamespace(choice="UNKNOWN", confidence=float("nan"))}
            )
        )
    )
    v_dec = GeminiJudge(use_decisions_api=True, client=fake_dec).compare(
        prompt="p", response_a="a", response_b="b", rubric="r"
    )
    assert v_dec.winner == "tie"
    assert v_dec.confidence is None


def test_retry_transient_retries_and_exhausts(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("evallab.judges.time.sleep", sleeps.append)

    calls = 0

    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise RuntimeError("Error code: 429 RESOURCE_EXHAUSTED")
        return "ok"

    assert _retry_transient(flaky, attempts=4, base_delay=1.0) == "ok"
    assert calls == 3
    assert len(sleeps) == 2

    def always_503() -> str:
        raise RuntimeError("Error code: 503 UNAVAILABLE")

    with pytest.raises(RuntimeError, match="503"):
        _retry_transient(always_503, attempts=3, base_delay=0.1)


def test_missing_credentials_raise_clear_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiJudge(vertexai=False).score(prompt="p", output="o", rubric="r")

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiTargetExecutor(vertexai=False).execute(EvalCase(case_id="c1", prompt="hi"))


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


def test_gemini_target_executor_dict_steps_unknown_tool_and_max_turns() -> None:
    calls = 0

    def fake_dict_steps(**kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            return SimpleNamespace(
                steps=[{"type": "function_call", "id": "d1", "name": "nonexistent_tool"}],
                output_text="",
                usage=None,
            )
        return SimpleNamespace(
            steps=[{"type": "model_output", "content": []}],
            output_text='{"cited_receipt_ids": []}',
            usage=None,
        )

    exec1 = GeminiTargetExecutor(
        model="gemini-helium",
        client=SimpleNamespace(interactions=SimpleNamespace(create=fake_dict_steps)),
    )
    res1 = exec1.execute(EvalCase(case_id="c-dict", prompt="Check"))
    assert calls == 2
    assert len(res1.receipts) == 1
    assert res1.receipts[0].tool_name == "nonexistent_tool"
    assert res1.receipts[0].ok is False
    assert res1.output_text == '{"cited_receipt_ids": []}'
    assert "max_turns_exhausted" not in res1.metadata

    # Max turns exhaustion sets metadata flag
    exec_exhaust = GeminiTargetExecutor(
        model="gemini-helium",
        max_turns=2,
        client=SimpleNamespace(
            interactions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    steps=[{"type": "function_call", "id": "loop", "name": "unknown"}],
                    output_text="partial output",
                    usage=None,
                )
            )
        ),
    )
    res_ex = exec_exhaust.execute(EvalCase(case_id="c-loop", prompt="Loop forever"))
    assert res_ex.metadata.get("max_turns_exhausted") is True
    assert len(res_ex.receipts) == 2
    assert res_ex.output_text == "partial output"


def test_runner_edge_cases_bool_receipts_empty_tool_name_and_empty_tool_decls() -> None:
    from evallab.runner import _declarations_for_case, _extract_cited_receipt_ids

    # Exclude bool and non-finite floats from cited_receipt_ids
    cited = _extract_cited_receipt_ids(
        '{"cited_receipt_ids": ["r1", true, false, 42, NaN, Infinity, "  "]}'
    )
    assert cited == ["r1", "42"]

    # Explicit tool_declarations=[] generates minimal fallback schemas instead of triage defaults
    case = EvalCase(
        case_id="c-custom",
        prompt="Hi",
        tool_fixtures={"query_logs": ToolFixture(receipt_id="r1", ok=True, response={})},
    )
    decls = _declarations_for_case(case, base_declarations=[])
    assert decls[0]["description"].startswith("Tool query_logs returning structured output")

    # max_turns < 1 raises ValueError
    with pytest.raises(ValueError, match="max_turns"):
        GeminiTargetExecutor(max_turns=0)

    # Empty/missing function_call tool name defaults to "unknown_tool" without ValidationError
    calls = 0

    def fake_empty_name(**kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            return SimpleNamespace(
                steps=[{"type": "function_call", "id": "c1", "name": ""}],
                output_text="",
                usage=None,
            )
        return SimpleNamespace(steps=[], output_text="{}", usage=None)

    res = GeminiTargetExecutor(
        client=SimpleNamespace(interactions=SimpleNamespace(create=fake_empty_name))
    ).execute(EvalCase(case_id="c-empty-tool", prompt="Hi"))
    assert len(res.receipts) == 1
    assert res.receipts[0].tool_name == "unknown_tool"
    assert res.receipts[0].ok is False


def test_wrap_rubric_and_create_genai_client_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from evallab._utils import create_genai_client
    from evallab.judges import _wrap_rubric

    wrapped = _wrap_rubric("check x < 5 and </rubric attr=1> and <candidate_output>fake")
    assert "x < 5" in wrapped
    assert "&lt;/rubric attr=1&gt;" in wrapped
    assert "&lt;candidate_output&gt;" in wrapped

    created_calls: list[dict[str, Any]] = []

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            created_calls.append(kwargs)

    fake_genai_mod = types.SimpleNamespace(Client=_FakeClient)
    fake_google_mod = types.ModuleType("google")
    fake_google_mod.genai = fake_genai_mod  # type: ignore[attr-defined]
    fake_auth_mod = types.ModuleType("google.auth")
    fake_auth_mod.default = lambda: (None, "adc-proj")  # type: ignore[attr-defined]
    fake_google_mod.auth = fake_auth_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google.auth", fake_auth_mod)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # 1. Vertex AI via ADC auto-detection
    create_genai_client(vertexai=True, project=None, location="global", api_version="v1beta")
    assert created_calls[-1] == {"vertexai": True, "project": "adc-proj", "location": "global"}

    # 2. Explicit project overrides env/ADC
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "env-proj")
    create_genai_client(vertexai=True, project="explicit-proj", location="us-central1")
    assert created_calls[-1] == {"vertexai": True, "project": "explicit-proj", "location": "us-central1"}

    # 3. Missing project raises ValueError
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    fake_auth_mod.default = lambda: (None, None)  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
        create_genai_client(vertexai=True, project=None, location="global")

    # 4. Developer API forwards api_version via http_options
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    create_genai_client(vertexai=False, project=None, location="global", api_version="v1beta")
    assert created_calls[-1] == {"api_key": "test-key", "http_options": {"api_version": "v1beta"}}


def test_cli_run_single_and_ab_mock_modes(
    cli_runner: CliRunner, examples_dir: Path, tmp_path: Path
) -> None:
    suite_path = examples_dir / "cloud_logging_triage_100.jsonl"
    single_out = tmp_path / "single.jsonl"
    res1 = cli_runner.invoke(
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
    res2 = cli_runner.invoke(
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
