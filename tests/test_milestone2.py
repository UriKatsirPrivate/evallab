from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from evallab import (
    CalibrationConfig,
    CalibrationSample,
    GeminiJudge,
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
from evallab.io import load_jsonl, write_jsonl
from evallab.labeling import load_labeled_keys

runner = CliRunner()
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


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
    # Prompt and rubric are preserved on metadata for downstream labeling/re-scoring
    assert records[0].metadata["prompt"] == cases[0].prompt
    assert records[0].metadata["rubric"] == cases[0].rubric


def test_blinded_labeling_hides_model_and_resumes(tmp_path: Path) -> None:
    cases = build_cloud_logging_triage_suite()[:4]
    records = run_suite(
        cases,
        MockTargetExecutor(model_name="secret-model-xyz"),
        judge=MockJudge(pass_substring="service", model="secret-judge-999"),
    )
    queue = build_blinded_queue([("run_a", records)], seed=7)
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

    # Verify blinding: neither model name nor judge name appeared in displayed cards
    rendered_text = "\n".join(printed)
    assert "secret-model-xyz" not in rendered_text
    assert "secret-judge-999" not in rendered_text

    # Resume skips the 2 already-labeled items
    already = load_labeled_keys(out_file)
    assert len(already) == 2
    remaining = build_blinded_queue([("run_a", records)], seed=7, already_labeled_keys=already)
    assert len(remaining) == 2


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

    # Feeding these flips into calibrate() fails position stability even with perfect kappa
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


def test_score_calibration_samples_rescores_across_judges() -> None:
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


def test_cli_milestone2_end_to_end_offline(tmp_path: Path) -> None:
    suite_path = EXAMPLES / "cloud_logging_triage_100.jsonl"
    base_path = tmp_path / "base.jsonl"
    cand_path = tmp_path / "cand.jsonl"

    r1 = runner.invoke(
        app,
        ["run", str(suite_path), "--mock", "--limit", "4", "--workers", "2", "--quiet", "--out", str(base_path)],
    )
    assert r1.exit_code == 0, r1.stdout
    r2 = runner.invoke(
        app,
        ["run", str(suite_path), "--mock", "--limit", "4", "--workers", "2", "--quiet", "--out", str(cand_path)],
    )
    assert r2.exit_code == 0, r2.stdout

    # 1. Blinded terminal labeling via CLI stdin
    labels_path = tmp_path / "human_labels.jsonl"
    r_label = runner.invoke(
        app,
        ["label", str(base_path), "--out", str(labels_path)],
        input="p\np\nf\np\n",
    )
    assert r_label.exit_code == 0, r_label.stdout
    labeled = load_jsonl(labels_path, CalibrationSample)
    assert len(labeled) == 4

    # 2. Position-bias probe CLI
    flips_path = tmp_path / "flips.jsonl"
    r_probe = runner.invoke(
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

    # 3. Re-score & calibrate CLI with flips -> UNCALIBRATED (exit 1)
    cal_html = tmp_path / "cal.html"
    scored_path = tmp_path / "scored.jsonl"
    r_score = runner.invoke(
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
