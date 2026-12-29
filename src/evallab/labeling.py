"""Blinded terminal labeling workflow producing CalibrationSample JSONL."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ANSI_ESC_RE = re.compile(r"\x1b[@-Z\\-_]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _sanitize_terminal_text(text: str) -> str:
    """Strip ANSI/OSC escape sequences and C0/C1 control chars (preserving \\n and \\t)."""
    cleaned = _ANSI_OSC_RE.sub("", text)
    cleaned = _ANSI_CSI_RE.sub("", cleaned)
    cleaned = _ANSI_ESC_RE.sub("", cleaned)
    return _CONTROL_RE.sub("", cleaned)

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

    for src_idx, (source_label, records) in enumerate(records_by_source):
        for rec_idx, rec in enumerate(records):
            sample_key = f"{src_idx}:{rec.case_id}:r{rec.run_index}:{rec_idx}"
            if sample_key in skip:
                continue
            suite_case = case_map.get(rec.case_id)
            prompt = str(rec.metadata.get("prompt") or (suite_case.prompt if suite_case else ""))
            rubric = str(rec.metadata.get("rubric") or (suite_case.rubric if suite_case else ""))
            persona = str(
                rec.metadata.get("persona") or (suite_case.persona if suite_case else "unknown")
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
    safe_case = _sanitize_terminal_text(item.case_id)
    safe_persona = _sanitize_terminal_text(item.persona)
    lines = [
        "=" * 72,
        f"[{index}/{total}] case={safe_case}  persona={safe_persona}  (model & judge hidden)",
        "-" * 72,
    ]
    if item.prompt:
        lines.append(f"PROMPT:\n{_sanitize_terminal_text(item.prompt)}\n")
    if item.rubric:
        lines.append(f"RUBRIC:\n{_sanitize_terminal_text(item.rubric)}\n")
    if show_invariants:
        inv_status = (
            "PASS (no invariant/receipt violations)"
            if not item.invariant_violations
            else "VIOLATIONS: " + ", ".join(_sanitize_terminal_text(v) for v in item.invariant_violations)
        )
        lines.append(f"DETERMINISTIC CHECKS: {inv_status}\n")
    lines.append(f"OUTPUT:\n{_sanitize_terminal_text(_pretty_output(item.output_text))}")
    lines.append("-" * 72)
    return "\n".join(lines)


def _to_calibration_sample(item: BlindedItem, *, human_pass: bool) -> CalibrationSample:
    rec = item.record
    judge_model = str(rec.metadata.get("judge_model") or "unjudged")
    raw_prob = rec.metadata.get("judge_probability")
    judge_prob = float(raw_prob) if isinstance(raw_prob, (int, float)) else None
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
