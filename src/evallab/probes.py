"""Automated A/B vs. B/A position-bias probe runner and multi-judge calibration scorer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from evallab._utils import run_ordered_concurrent
from evallab.judges import Judge, PairwiseJudge
from evallab.schemas import CalibrationSample, EvalCase, EvalRecord, PairwiseFlipSample


@dataclass(frozen=True)
class ProbeSummary:
    """Aggregate summary of an A/B vs. B/A position-bias probe run."""

    samples: list[PairwiseFlipSample]
    probe_count: int
    flip_count: int
    flip_rate: float
    primacy_flips: int
    recency_flips: int
    tie_pairs: int


def _invert_slot(winner: Literal["A", "B", "tie"]) -> Literal["A", "B", "tie"]:
    if winner == "A":
        return "B"
    if winner == "B":
        return "A"
    return "tie"


def _index_unique_records(
    records: list[EvalRecord],
    label: str,
) -> dict[tuple[str, int], EvalRecord]:
    indexed: dict[tuple[str, int], EvalRecord] = {}
    for rec in records:
        key = (rec.case_id, rec.run_index)
        if key in indexed:
            raise ValueError(
                f"Duplicate (case_id, run_index)={key!r} found in {label}; "
                "each trial key must be unique."
            )
        indexed[key] = rec
    return indexed


def _probe_one_pair(
    case_id: str,
    prompt: str,
    rubric: str,
    output_a: str,
    output_b: str,
    judge: PairwiseJudge,
) -> PairwiseFlipSample:
    # Presentation 1: (A, B) -> slot A is candidate A, slot B is candidate B
    ab = judge.compare(
        prompt=prompt,
        response_a=output_a,
        response_b=output_b,
        rubric=rubric,
    )
    # Presentation 2: (B, A) -> slot A is candidate B, slot B is candidate A
    ba = judge.compare(
        prompt=prompt,
        response_a=output_b,
        response_b=output_a,
        rubric=rubric,
    )
    return PairwiseFlipSample(
        case_id=case_id,
        winner_ab=ab.winner,
        winner_ba=_invert_slot(ba.winner),
    )


def run_position_bias_probes(
    records_a: list[EvalRecord],
    records_b: list[EvalRecord],
    judge: PairwiseJudge,
    *,
    suite_cases: list[EvalCase] | None = None,
    max_workers: int = 1,
    limit: int | None = None,
    on_progress: Callable[[int, int, PairwiseFlipSample], None] | None = None,
) -> ProbeSummary:
    """Run paired A/B and B/A comparisons to measure presentation-order flip bias.

    Each input list must contain unique ``(case_id, run_index)`` pairs (duplicates raise
    ``ValueError``). For records with ``run_index > 0``, emitted ``PairwiseFlipSample``
    entries rewrite ``case_id`` to ``"{case_id}#r{run_index}"``.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1")

    case_map = {c.case_id: c for c in (suite_cases or [])}
    map_a = _index_unique_records(records_a, "records_a")
    map_b = _index_unique_records(records_b, "records_b")
    common_keys = sorted(map_a.keys() & map_b.keys())
    if not common_keys:
        raise ValueError("No overlapping (case_id, run_index) records between baseline and candidate.")
    if limit is not None:
        common_keys = common_keys[:limit]

    jobs: list[tuple[str, str, str, str, str]] = []
    for key in common_keys:
        ra = map_a[key]
        rb = map_b[key]
        sc = case_map.get(ra.case_id)
        prompt = str(
            (sc.prompt if sc and sc.prompt else None)
            or ra.metadata.get("prompt")
            or rb.metadata.get("prompt")
            or f"Evaluate triage output for {ra.case_id}."
        )
        rubric = str(
            (sc.rubric if sc and sc.rubric else None)
            or ra.metadata.get("rubric")
            or rb.metadata.get("rubric")
            or "Accuracy, grounding, and completeness of the response."
        )
        label_id = ra.case_id if ra.run_index == 0 else f"{ra.case_id}#r{ra.run_index}"
        jobs.append((label_id, prompt, rubric, ra.output_text, rb.output_text))

    samples = run_ordered_concurrent(
        jobs,
        lambda job: _probe_one_pair(job[0], job[1], job[2], job[3], job[4], judge),
        max_workers=max_workers,
        on_progress=on_progress,
    )

    primacy = sum(1 for s in samples if s.winner_ab == "A" and s.winner_ba == "B")
    recency = sum(1 for s in samples if s.winner_ab == "B" and s.winner_ba == "A")
    flips = sum(1 for s in samples if s.is_flip)
    ties = sum(1 for s in samples if s.winner_ab == "tie" or s.winner_ba == "tie")

    return ProbeSummary(
        samples=samples,
        probe_count=len(samples),
        flip_count=flips,
        flip_rate=round(flips / len(samples), 4) if samples else 0.0,
        primacy_flips=primacy,
        recency_flips=recency,
        tie_pairs=ties,
    )


def score_calibration_samples(
    samples: list[CalibrationSample],
    judge: Judge,
    *,
    suite_cases: list[EvalCase] | None = None,
    max_workers: int = 1,
    on_progress: Callable[[int, int, CalibrationSample], None] | None = None,
) -> list[CalibrationSample]:
    """Re-score human-labeled CalibrationSamples with another Judge for head-to-head calibration."""
    if not samples:
        raise ValueError("No CalibrationSample entries provided.")
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")

    case_map = {c.case_id: c for c in (suite_cases or [])}

    def _score_one(sample: CalibrationSample) -> CalibrationSample:
        sc = case_map.get(sample.case_id)
        prompt = str((sc.prompt if sc and sc.prompt else None) or sample.metadata.get("prompt") or "")
        rubric = str((sc.rubric if sc and sc.rubric else None) or sample.metadata.get("rubric") or "")
        raw_output = sample.metadata.get("output_text")
        if "output_text" not in sample.metadata or raw_output is None:
            raise ValueError(
                f"Sample '{sample.case_id}' is missing metadata.output_text required for judge scoring."
            )
        output = str(raw_output)
        if not rubric:
            raise ValueError(
                f"Sample '{sample.case_id}' is missing metadata.rubric (or pass --suite)."
            )
        verdict = judge.score(prompt=prompt, output=output, rubric=rubric)
        return CalibrationSample.model_validate(
            {
                **sample.model_dump(),
                "judge_pass": verdict.passed,
                "judge_probability": verdict.probability,
                "judge_model": verdict.model,
                "metadata": {
                    **sample.metadata,
                    "judge_reason": verdict.reason,
                    "judge_confidence": verdict.confidence,
                },
            }
        )

    return run_ordered_concurrent(
        samples,
        _score_one,
        max_workers=max_workers,
        on_progress=on_progress,
    )
