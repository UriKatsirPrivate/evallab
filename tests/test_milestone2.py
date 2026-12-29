from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from evallab import (
    CalibrationConfig,
    CalibrationSample,
    EvalCase,
    EvalRecord,
    GeminiJudge,
    JudgeVerdict,
    MockJudge,
    MockTargetExecutor,
    PairwiseFlipSample,
    build_blinded_queue,
    calibrate,
    run_blinded_labeling,
    run_position_bias_probes,
    run_suite,
    score_calibration_samples,
)
from evallab.cli import app
from evallab.datasets import build_cloud_logging_triage_suite
from evallab.io import load_jsonl
from evallab.labeling import load_labeled_keys


def test_concurrent_run_suite_preserves_order_and_progress() -> None:
    cases = build_cloud_logging_triage_suite()[:12]
    seen_progress: list[tuple[int, int, str]] = []
    records = run_suite(
        cases,
        MockTargetExecutor(model_name="mock-fast"),
        repeats=2,
        judge=MockJudge(pass_substring="service"),
        max_workers=4,
        on_progress=lambda done, total, rec: seen_progress.append((done, total, rec.case_id)),
    )
    assert len(records) == 24
    expected_pairs = [(c.case_id, r) for c in cases for r in range(2)]
    assert [(rec.case_id, rec.run_index) for rec in records] == expected_pairs
    assert len(seen_progress) == 24
    assert seen_progress[-1][0] == 24
    assert seen_progress[-1][1] == 24
    assert records[0].metadata["prompt"] == cases[0].prompt
    assert records[0].metadata["rubric"] == cases[0].rubric


def test_run_suite_validation_empty_and_unjudged_default() -> None:
    executor = MockTargetExecutor(model_name="mock-fast")
    with pytest.raises(ValueError, match="repeats"):
        run_suite([], executor, repeats=0)
    with pytest.raises(ValueError, match="max_workers"):
        run_suite([], executor, max_workers=0)
    assert run_suite([], executor) == []

    cases = build_cloud_logging_triage_suite()[:2]
    records = run_suite(cases, executor, judge=None)
    assert len(records) == 2
    assert all(r.passed is True for r in records)
    assert "judge_model" not in records[0].metadata


def test_blinded_labeling_hides_model_and_resumes_across_reordered_inputs(tmp_path: Path) -> None:
    cases = build_cloud_logging_triage_suite()[:4]
    records_a = run_suite(
        cases[:2],
        MockTargetExecutor(model_name="secret-model-xyz"),
        judge=MockJudge(pass_substring="service", model="secret-judge-999"),
    )
    records_b = run_suite(
        cases[2:],
        MockTargetExecutor(model_name="secret-model-abc"),
        judge=MockJudge(pass_substring="service", model="secret-judge-888"),
    )
    queue = build_blinded_queue([("run_a", records_a), ("run_b", records_b)], seed=7)
    assert len(queue) == 4

    printed: list[str] = []
    answers = iter(["p", "f", "q"])
    out_file = tmp_path / "labels.jsonl"
    first_batch = run_blinded_labeling(
        queue,
        out_file,
        input_fn=lambda _prompt: next(answers),
        output_fn=printed.append,
    )
    assert len(first_batch) == 2
    assert [s.human_pass for s in first_batch] == [True, False]

    rendered_text = "\n".join(printed)
    assert "secret-model-xyz" not in rendered_text
    assert "secret-judge-999" not in rendered_text

    # Resume with REORDERED sources still skips the exact 2 already-labeled items
    already = load_labeled_keys(out_file)
    assert len(already) == 2
    remaining = build_blinded_queue(
        [("run_b", records_b), ("run_a", records_a)], seed=7, already_labeled_keys=already
    )
    assert len(remaining) == 2
    assert {item.sample_key for item in remaining}.isdisjoint(already)

    # Subsetted source also preserves resume keys
    subset_remaining = build_blinded_queue(
        [("run_b", records_b)], seed=7, already_labeled_keys=already
    )
    assert {item.sample_key for item in subset_remaining}.isdisjoint(already)


def test_labeling_interactive_edges_and_queue_options(tmp_path: Path) -> None:
    assert load_labeled_keys(tmp_path / "nonexistent.jsonl") == set()

    suite = [EvalCase(case_id=f"c{i}", prompt=f"P{i}", rubric=f"R{i}", persona="novice") for i in range(3)]
    recs = [EvalRecord(case_id=f"c{i}", passed=True, output_text=f"out {i}") for i in range(3)]

    limited = build_blinded_queue([("src", recs)], suite_cases=suite, limit=2, seed=1)
    assert len(limited) == 2
    assert all(item.prompt.startswith("P") and item.rubric.startswith("R") for item in limited)
    assert all(item.persona == "novice" for item in limited)

    # Invalid input reprompting, skip ('s'), show_invariants=False, and EOFError preserving flushed labels
    queue = build_blinded_queue([("src", recs)], suite_cases=suite, seed=1)
    out_file = tmp_path / "interactive.jsonl"
    responses = iter(["bogus", "s", "p"])

    def _input(_prompt: str) -> str:
        try:
            return next(responses)
        except StopIteration as exc:
            raise EOFError from exc

    printed: list[str] = []
    saved = run_blinded_labeling(
        queue,
        out_file,
        show_invariants=False,
        input_fn=_input,
        output_fn=printed.append,
    )
    assert len(saved) == 1
    assert saved[0].human_pass is True
    assert any("Invalid input" in line for line in printed)
    assert any("Skipped." in line for line in printed)
    assert all("DETERMINISTIC CHECKS:" not in line for line in printed)
    assert len(load_jsonl(out_file, CalibrationSample)) == 1


def test_position_bias_probes_detect_primacy_flips_and_feed_calibrate() -> None:
    cases = build_cloud_logging_triage_suite()[:6]
    base = run_suite(cases, MockTargetExecutor(model_name="base"))
    cand = run_suite(cases, MockTargetExecutor(model_name="cand"))

    biased_judge = MockJudge(model="biased-first", always_pick_slot="A")
    summary = run_position_bias_probes(base, cand, biased_judge, max_workers=3)
    assert summary.probe_count == 6
    assert summary.flip_count == 6
    assert summary.primacy_flips == 6
    assert summary.recency_flips == 0
    assert summary.flip_rate == 1.0
    assert [s.case_id for s in summary.samples] == sorted(c.case_id for c in cases)

    perfect_labels = [
        CalibrationSample(
            case_id=c.case_id,
            human_pass=(i % 2 == 0),
            judge_pass=(i % 2 == 0),
            judge_probability=0.95 if i % 2 == 0 else 0.05,
            judge_model="biased-first",
        )
        for i, c in enumerate(cases)
    ]
    cal = calibrate(
        perfect_labels,
        pairwise_flips=summary.samples,
        config=CalibrationConfig(max_position_flip_rate=0.10),
    )
    assert cal.calibrated is False
    assert cal.position_flip_rate == 1.0
    assert any("Position-bias flip rate" in r for r in cal.reasons)


def test_position_bias_probes_edges_duplicates_recency_ties_and_suffixing() -> None:
    # Duplicate (case_id, run_index) raises ValueError
    dup = [EvalRecord(case_id="c1", run_index=0, passed=True), EvalRecord(case_id="c1", run_index=0, passed=False)]
    with pytest.raises(ValueError, match="Duplicate"):
        run_position_bias_probes(dup, [EvalRecord(case_id="c1", run_index=0, passed=True)], MockJudge())

    # No overlapping keys raises ValueError
    with pytest.raises(ValueError, match="No overlapping"):
        run_position_bias_probes(
            [EvalRecord(case_id="a", passed=True)],
            [EvalRecord(case_id="b", passed=True)],
            MockJudge(),
        )

    # Recency flips (always pick slot B), run_index > 0 suffixing, and limit
    rec_a = [
        EvalRecord(case_id="c1", run_index=0, passed=True, output_text="x"),
        EvalRecord(case_id="c1", run_index=1, passed=True, output_text="x"),
        EvalRecord(case_id="c2", run_index=0, passed=True, output_text="x"),
    ]
    rec_b = [
        EvalRecord(case_id="c1", run_index=0, passed=True, output_text="y"),
        EvalRecord(case_id="c1", run_index=1, passed=True, output_text="y"),
        EvalRecord(case_id="c2", run_index=0, passed=True, output_text="y"),
    ]
    recency_summary = run_position_bias_probes(
        rec_a, rec_b, MockJudge(always_pick_slot="B"), limit=2
    )
    assert recency_summary.probe_count == 2
    assert recency_summary.recency_flips == 2
    assert recency_summary.primacy_flips == 0
    assert [s.case_id for s in recency_summary.samples] == ["c1", "c1#r1"]

    # Ties counted in tie_pairs and not in flip_count
    tie_summary = run_position_bias_probes(
        rec_a[:1], rec_b[:1], MockJudge(always_pick_slot="tie")
    )
    assert tie_summary.tie_pairs == 1
    assert tie_summary.flip_count == 0


def test_gemini_judge_compare_decisions_and_interactions() -> None:
    fake_dec = SimpleNamespace(
        decisions=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                answers={"winner": SimpleNamespace(type="choice", choice="B", confidence=0.88)}
            )
        )
    )
    dj = GeminiJudge(use_decisions_api=True, client=fake_dec)
    v1 = dj.compare(prompt="p", response_a="a", response_b="b", rubric="r")
    assert v1.winner == "B"
    assert v1.confidence == 0.88

    fake_inter = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                output_text=json.dumps({"winner": "A", "reason": "A is grounded"})
            )
        )
    )
    ij = GeminiJudge(model="gemini-helium", client=fake_inter)
    v2 = ij.compare(prompt="p", response_a="a", response_b="b", rubric="r")
    assert v2.winner == "A"
    assert v2.reason == "A is grounded"


def test_score_calibration_samples_rescores_empty_output_and_validates() -> None:
    cases = build_cloud_logging_triage_suite()[:4]
    records = run_suite(
        cases,
        MockTargetExecutor(model_name="m1", fail_schema_case_ids={cases[1].case_id}),
    )
    samples = [
        CalibrationSample(
            case_id=r.case_id,
            human_pass=(i != 1),
            judge_pass=False,
            output_tokens=100,
            judge_model="unjudged",
            metadata={
                "prompt": r.metadata["prompt"],
                "rubric": r.metadata["rubric"],
                "output_text": r.output_text,
            },
        )
        for i, r in enumerate(records)
    ]
    rescored = score_calibration_samples(
        samples,
        MockJudge(pass_substring="service", model="new-judge"),
        max_workers=2,
    )
    assert len(rescored) == 4
    assert all(s.judge_model == "new-judge" for s in rescored)
    assert [s.judge_pass for s in rescored] == [True, False, True, True]
    assert [s.human_pass for s in rescored] == [True, False, True, True]

    # Legitimate empty string "" output_text is scored (not rejected as missing)
    empty_out_sample = CalibrationSample(
        case_id=cases[0].case_id,
        human_pass=False,
        judge_pass=True,
        metadata={"output_text": ""},
    )
    scored_empty = score_calibration_samples(
        [empty_out_sample], MockJudge(pass_substring="service"), suite_cases=cases
    )
    assert scored_empty[0].judge_pass is False

    # Missing output_text or None raises ValueError
    with pytest.raises(ValueError, match="missing metadata.output_text"):
        score_calibration_samples(
            [CalibrationSample(case_id="c1", human_pass=True, judge_pass=True, metadata={"rubric": "r"})],
            MockJudge(),
        )
    with pytest.raises(ValueError, match="missing metadata.output_text"):
        score_calibration_samples(
            [
                CalibrationSample(
                    case_id="c1",
                    human_pass=True,
                    judge_pass=True,
                    metadata={"rubric": "r", "output_text": None},
                )
            ],
            MockJudge(),
        )
    with pytest.raises(ValueError, match="missing metadata.rubric"):
        score_calibration_samples(
            [CalibrationSample(case_id="c1", human_pass=True, judge_pass=True, metadata={"output_text": "hi"})],
            MockJudge(),
        )

    # Custom judge returning out-of-range probability fails Pydantic validation
    class _BadProbJudge:
        model = "bad-prob"

        def score(self, *, prompt: str, output: str, rubric: str) -> JudgeVerdict:
            return JudgeVerdict(passed=True, probability=1.5, model=self.model)

    with pytest.raises(ValidationError):
        score_calibration_samples([empty_out_sample], _BadProbJudge(), suite_cases=cases)


def test_suite_takes_precedence_over_tampered_metadata_and_handles_edge_cases(tmp_path: Path) -> None:
    from evallab._utils import run_ordered_concurrent

    # run_ordered_concurrent preserves legitimate None results
    assert run_ordered_concurrent([1, 2, 3], lambda x: None if x == 2 else x, max_workers=2) == [
        1,
        None,
        3,
    ]

    # limit < 1 rejected in run_position_bias_probes
    rec_a = [EvalRecord(case_id="c1", passed=True, output_text="a")]
    rec_b = [EvalRecord(case_id="c1", passed=True, output_text="b")]
    with pytest.raises(ValueError, match="limit must be >= 1"):
        run_position_bias_probes(rec_a, rec_b, MockJudge(), limit=0)
    with pytest.raises(ValueError, match="limit must be >= 1"):
        run_position_bias_probes(rec_a, rec_b, MockJudge(), limit=-1)

    # Suite prompt & rubric override tampered metadata in probes, scoring, and labeling
    suite = [EvalCase(case_id="c1", prompt="AUTH_PROMPT", rubric="AUTH_RUBRIC", persona="novice")]
    tampered_a = [
        EvalRecord(
            case_id="c1",
            passed=True,
            output_text="ok",
            metadata={
                "prompt": "EVIL_PROMPT",
                "rubric": "EVIL_RUBRIC",
                "judge_probability": float("nan"),
            },
        )
    ]
    tampered_b = [
        EvalRecord(
            case_id="c1",
            passed=True,
            output_text="ok2",
            metadata={"prompt": "EVIL_PROMPT", "rubric": "EVIL_RUBRIC"},
        )
    ]

    seen_probe_args: list[tuple[str, str]] = []

    class _CapturingJudge:
        model = "cap"

        def score(self, *, prompt: str, output: str, rubric: str) -> JudgeVerdict:
            seen_probe_args.append((prompt, rubric))
            return JudgeVerdict(passed=True, probability=0.9, model=self.model)

        def compare(self, *, prompt: str, response_a: str, response_b: str, rubric: str):
            seen_probe_args.append((prompt, rubric))
            return MockJudge().compare(
                prompt=prompt, response_a=response_a, response_b=response_b, rubric=rubric
            )

    run_position_bias_probes(tampered_a, tampered_b, _CapturingJudge(), suite_cases=suite)
    assert seen_probe_args and all(p == "AUTH_PROMPT" and r == "AUTH_RUBRIC" for p, r in seen_probe_args)

    seen_probe_args.clear()
    tampered_sample = CalibrationSample(
        case_id="c1",
        human_pass=True,
        judge_pass=False,
        metadata={"prompt": "EVIL_PROMPT", "rubric": "EVIL_RUBRIC", "output_text": "out"},
    )
    score_calibration_samples([tampered_sample], _CapturingJudge(), suite_cases=suite)
    assert seen_probe_args == [("AUTH_PROMPT", "AUTH_RUBRIC")]

    # Blinded labeling prefers suite prompt/rubric and safely converts NaN judge_probability to None
    queue = build_blinded_queue([("src", tampered_a)], suite_cases=suite)
    assert queue[0].prompt == "AUTH_PROMPT"
    assert queue[0].rubric == "AUTH_RUBRIC"
    assert queue[0].persona == "novice"
    saved = run_blinded_labeling(
        queue,
        tmp_path / "nan_prob.jsonl",
        input_fn=lambda _p: "p",
        output_fn=lambda _s: None,
    )
    assert saved[0].judge_probability is None


def test_cli_milestone2_end_to_end_offline(
    cli_runner: CliRunner, examples_dir: Path, tmp_path: Path
) -> None:
    suite_path = examples_dir / "cloud_logging_triage_100.jsonl"
    base_path = tmp_path / "base.jsonl"
    cand_path = tmp_path / "cand.jsonl"

    r1 = cli_runner.invoke(
        app,
        ["run", str(suite_path), "--mock", "--limit", "4", "--workers", "2", "--quiet", "--out", str(base_path)],
    )
    assert r1.exit_code == 0, r1.stdout
    r2 = cli_runner.invoke(
        app,
        ["run", str(suite_path), "--mock", "--limit", "4", "--workers", "2", "--quiet", "--out", str(cand_path)],
    )
    assert r2.exit_code == 0, r2.stdout

    labels_path = tmp_path / "human_labels.jsonl"
    r_label = cli_runner.invoke(
        app,
        ["label", str(base_path), "--out", str(labels_path)],
        input="p\np\nf\np\n",
    )
    assert r_label.exit_code == 0, r_label.stdout
    labeled = load_jsonl(labels_path, CalibrationSample)
    assert len(labeled) == 4

    flips_path = tmp_path / "flips.jsonl"
    r_probe = cli_runner.invoke(
        app,
        [
            "probe-bias",
            str(base_path),
            str(cand_path),
            "--judge",
            "mock-biased",
            "--workers",
            "2",
            "--quiet",
            "--out",
            str(flips_path),
        ],
    )
    assert r_probe.exit_code == 0, r_probe.stdout
    flips = load_jsonl(flips_path, PairwiseFlipSample)
    assert len(flips) == 4

    cal_html = tmp_path / "cal.html"
    scored_path = tmp_path / "scored.jsonl"
    r_score = cli_runner.invoke(
        app,
        [
            "score-judge",
            str(labels_path),
            "--judge",
            "mock",
            "--workers",
            "2",
            "--quiet",
            "--flips",
            str(flips_path),
            "--out",
            str(scored_path),
            "--calibrate",
            "--html",
            str(cal_html),
        ],
    )
    assert r_score.exit_code == 1
    assert "UNCALIBRATED" in r_score.stdout
    assert cal_html.is_file()
    assert "100.0%" in cal_html.read_text(encoding="utf-8")
