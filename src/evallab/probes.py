"""Automated A/B vs. B/A position-bias probe runner and multi-judge calibration scorer."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import threading
from typing import Literal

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
    """Run paired A/B and B/A comparisons to measure presentation-order flip bias."""
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")

    case_map = {c.case_id: c for c in (suite_cases or [])}
    map_a = {(r.case_id, r.run_index): r for r in records_a}
    map_b = {(r.case_id, r.run_index): r for r in records_b}
    common_keys = sorted(set(map_a) & set(map_b))
    if not common_keys:
        raise ValueError("No overlapping (case_id, run_index) records between baseline and candidate.")
    if limit is not None:
        common_keys = common_keys[:limit]

    jobs: list[tuple[int, str, str, str, str, str]] = []
    for idx, key in enumerate(common_keys):
        ra = map_a[key]
        rb = map_b[key]
        sc = case_map.get(ra.case_id)
        prompt = str(
            ra.metadata.get("prompt")
            or rb.metadata.get("prompt")
            or (sc.prompt if sc else f"Evaluate triage output for {ra.case_id}.")
        )
        rubric = str(
            ra.metadata.get("rubric")
            or rb.metadata.get("rubric")
            or (sc.rubric if sc else "Accuracy, grounding, and completeness of the response.")
        )
        label_id = ra.case_id if ra.run_index == 0 else f"{ra.case_id}#r{ra.run_index}"
        jobs.append((idx, label_id, prompt, rubric, ra.output_text, rb.output_text))

    total = len(jobs)
    ordered: list[PairwiseFlipSample | None] = [None] * total

    if max_workers == 1 or total == 1:
        for idx, cid, prompt, rubric, out_a, out_b in jobs:
            sample = _probe_one_pair(cid, prompt, rubric, out_a, out_b, judge)
            ordered[idx] = sample
            if on_progress is not None:
                on_progress(idx + 1, total, sample)
    else:
        completed = 0
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=min(max_workers, total)) as pool:
            futs = {
                pool.submit(_probe_one_pair, cid, prompt, rubric, out_a, out_b, judge): idx
                for idx, cid, prompt, rubric, out_a, out_b in jobs
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                sample = fut.result()
                ordered[idx] = sample
                if on_progress is not None:
                    with lock:
                        completed += 1
                        on_progress(completed, total, sample)

    samples = [s for s in ordered if s is not None]
    primacy = sum(1 for s in samples if s.winner_ab == "A" and s.winner_ba == "B")
    recency = sum(1 for s in samples if s.winner_ab == "B" and s.winner_ba == "A")
    flips = primacy + recency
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
        prompt = str(sample.metadata.get("prompt") or (sc.prompt if sc else ""))
        rubric = str(sample.metadata.get("rubric") or (sc.rubric if sc else ""))
        output = str(sample.metadata.get("output_text") or "")
        if not output:
            raise ValueError(
                f"Sample '{sample.case_id}' is missing metadata.output_text required for judge scoring."
            )
        if not rubric:
            raise ValueError(
                f"Sample '{sample.case_id}' is missing metadata.rubric (or pass --suite)."
            )
        verdict = judge.score(prompt=prompt, output=output, rubric=rubric)
        return sample.model_copy(
            update={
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

    total = len(samples)
    if max_workers == 1 or total == 1:
        out: list[CalibrationSample] = []
        for idx, s in enumerate(samples, start=1):
            scored = _score_one(s)
            out.append(scored)
            if on_progress is not None:
                on_progress(idx, total, scored)
        return out

    ordered: list[CalibrationSample | None] = [None] * total
    completed = 0
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=min(max_workers, total)) as pool:
        futs = {pool.submit(_score_one, s): idx for idx, s in enumerate(samples)}
        for fut in as_completed(futs):
            idx = futs[fut]
            scored = fut.result()
            ordered[idx] = scored
            if on_progress is not None:
                with lock:
                    completed += 1
                    on_progress(completed, total, scored)
    return [s for s in ordered if s is not None]
