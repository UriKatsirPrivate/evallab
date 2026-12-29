"""Blinded terminal labeling workflow producing CalibrationSample JSONL."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from evallab._utils import sanitize_terminal_text
from evallab.invariants import evaluate_record
from evallab.io import load_jsonl
from evallab.schemas import CalibrationSample, EvalCase, EvalRecord


@dataclass(frozen=True)
class BlindedItem:
    """One model output anonymized for human review."""

    sample_key: str
    case_id: str
    persona: str
    prompt: str
    rubric: str
    output_text: str
    invariant_violations: list[str]
    record: EvalRecord
    source_label: str


def _stable_source_id(source_label: str) -> str:
    """Derive a blinded, position-independent source digest for stable resume keys."""
    return hashlib.sha256(source_label.encode("utf-8")).hexdigest()[:12]


def build_blinded_queue(
    records_by_source: list[tuple[str, list[EvalRecord]]],
    *,
    suite_cases: list[EvalCase] | None = None,
    seed: int = 42,
    already_labeled_keys: set[str] | None = None,
    limit: int | None = None,
) -> list[BlindedItem]:
    """Assemble and deterministically shuffle anonymized items for human labeling."""
    case_map = {c.case_id: c for c in (suite_cases or [])}
    skip = already_labeled_keys or set()
    items: list[BlindedItem] = []

    for source_label, records in records_by_source:
        src_id = _stable_source_id(source_label)
        for rec_idx, rec in enumerate(records):
            sample_key = f"{src_id}:{rec.case_id}:r{rec.run_index}:{rec_idx}"
            if sample_key in skip:
                continue
            suite_case = case_map.get(rec.case_id)
            prompt = str(
                (suite_case.prompt if suite_case and suite_case.prompt else None)
                or rec.metadata.get("prompt")
                or ""
            )
            rubric = str(
                (suite_case.rubric if suite_case and suite_case.rubric else None)
                or rec.metadata.get("rubric")
                or ""
            )
            persona = str(
                (suite_case.persona if suite_case else None)
                or rec.metadata.get("persona")
                or "unknown"
            )
            inv = evaluate_record(rec)
            items.append(
                BlindedItem(
                    sample_key=sample_key,
                    case_id=rec.case_id,
                    persona=persona,
                    prompt=prompt,
                    rubric=rubric,
                    output_text=rec.output_text,
                    invariant_violations=inv.violations,
                    record=rec,
                    source_label=source_label,
                )
            )

    rng = random.Random(seed)
    rng.shuffle(items)
    if limit is not None:
        return items[:limit]
    return items


def _pretty_output(text: str) -> str:
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return text
    return json.dumps(parsed, indent=2, ensure_ascii=False)


def _format_card(item: BlindedItem, index: int, total: int, *, show_invariants: bool) -> str:
    safe_case = sanitize_terminal_text(item.case_id)
    safe_persona = sanitize_terminal_text(item.persona)
    lines = [
        "=" * 72,
        f"[{index}/{total}] case={safe_case}  persona={safe_persona}  (model & judge hidden)",
        "-" * 72,
    ]
    if item.prompt:
        lines.append(f"PROMPT:\n{sanitize_terminal_text(item.prompt)}\n")
    if item.rubric:
        lines.append(f"RUBRIC:\n{sanitize_terminal_text(item.rubric)}\n")
    if show_invariants:
        inv_status = (
            "PASS (no invariant/receipt violations)"
            if not item.invariant_violations
            else "VIOLATIONS: "
            + ", ".join(sanitize_terminal_text(v) for v in item.invariant_violations)
        )
        lines.append(f"DETERMINISTIC CHECKS: {inv_status}\n")
    lines.append(f"OUTPUT:\n{sanitize_terminal_text(_pretty_output(item.output_text))}")
    lines.append("-" * 72)
    return "\n".join(lines)


def _to_calibration_sample(item: BlindedItem, *, human_pass: bool) -> CalibrationSample:
    rec = item.record
    judge_model = str(rec.metadata.get("judge_model") or "unjudged")
    raw_prob = rec.metadata.get("judge_probability")
    judge_prob: float | None = None
    if isinstance(raw_prob, (int, float)) and not isinstance(raw_prob, bool):
        parsed_prob = float(raw_prob)
        if math.isfinite(parsed_prob) and 0.0 <= parsed_prob <= 1.0:
            judge_prob = parsed_prob
    tokens = rec.output_tokens
    if tokens is None and rec.output_text:
        tokens = max(1, len(rec.output_text) // 4)

    meta: dict[str, Any] = {
        "sample_key": item.sample_key,
        "source_label": item.source_label,
        "source_model": rec.metadata.get("model"),
        "persona": item.persona,
        "run_index": rec.run_index,
        "prompt": item.prompt,
        "rubric": item.rubric,
        "output_text": rec.output_text,
        "invariant_violations": item.invariant_violations,
    }
    return CalibrationSample(
        case_id=item.case_id,
        human_pass=human_pass,
        judge_pass=rec.passed,
        judge_probability=judge_prob,
        output_tokens=tokens,
        judge_model=judge_model,
        metadata=meta,
    )


def run_blinded_labeling(
    items: list[BlindedItem],
    out_path: Path,
    *,
    show_invariants: bool = True,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> list[CalibrationSample]:
    """Run interactive blinded terminal labeling, appending each verdict immediately to JSONL."""
    resolved = out_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    labeled: list[CalibrationSample] = []
    total = len(items)

    with resolved.open("a", encoding="utf-8") as fh:
        for idx, item in enumerate(items, start=1):
            output_fn(_format_card(item, idx, total, show_invariants=show_invariants))
            while True:
                try:
                    raw = input_fn("Verdict [p=pass, f=fail, s=skip, q=quit]: ")
                except EOFError:
                    return labeled
                choice = raw.strip().lower()
                if choice in ("p", "pass", "y", "yes", "1"):
                    sample = _to_calibration_sample(item, human_pass=True)
                    fh.write(sample.model_dump_json() + "\n")
                    fh.flush()
                    labeled.append(sample)
                    break
                if choice in ("f", "fail", "n", "no", "0"):
                    sample = _to_calibration_sample(item, human_pass=False)
                    fh.write(sample.model_dump_json() + "\n")
                    fh.flush()
                    labeled.append(sample)
                    break
                if choice in ("s", "skip"):
                    output_fn("Skipped.")
                    break
                if choice in ("q", "quit"):
                    output_fn(f"Saved {len(labeled)} label(s) to {resolved}. Exiting.")
                    return labeled
                output_fn("Invalid input. Enter p (pass), f (fail), s (skip), or q (quit).")

    return labeled


def load_labeled_keys(out_path: Path) -> set[str]:
    """Return sample_key values already recorded in an existing CalibrationSample JSONL."""
    if not out_path.resolve().is_file():
        return set()
    existing = load_jsonl(out_path, CalibrationSample)
    return {
        str(s.metadata["sample_key"])
        for s in existing
        if isinstance(s.metadata.get("sample_key"), str)
    }
