"""Deterministic hard invariants and code-enforced execution-receipt vetoes."""

from __future__ import annotations

import json

from evallab.schemas import EvalRecord, InvariantResult


def evaluate_record(
    record: EvalRecord,
    *,
    strict_conjunction: bool = True,
    require_receipt_grounding: bool = True,
) -> InvariantResult:
    """Validate deterministic constraints and tool-call execution receipts.

    Under strict conjunction, any single invariant failure or ungrounded receipt
    citation vetoes the run regardless of its upstream judge score.
    """
    violations: list[str] = []
    receipt_vetoed = False

    if record.require_valid_json:
        try:
            json.loads(record.output_text)
        except (ValueError, TypeError):
            violations.append("invalid_json_output")

    for sub in record.required_substrings:
        if sub not in record.output_text:
            violations.append(f"missing_substring:{sub}")

    for sub in record.forbidden_substrings:
        if sub in record.output_text:
            violations.append(f"forbidden_substring:{sub}")

    called_tools = {r.tool_name for r in record.receipts if r.ok}
    for req_tool in record.required_tools:
        if req_tool not in called_tools:
            violations.append(f"missing_required_tool:{req_tool}")

    all_called_tools = {r.tool_name for r in record.receipts}
    for bad_tool in record.forbidden_tools:
        if bad_tool in all_called_tools:
            violations.append(f"called_forbidden_tool:{bad_tool}")

    if require_receipt_grounding and record.cited_receipt_ids:
        valid_ids = {r.receipt_id for r in record.receipts if r.ok}
        for cited in record.cited_receipt_ids:
            if cited not in valid_ids:
                receipt_vetoed = True
                violations.append(f"ungrounded_receipt:{cited}")

    if strict_conjunction:
        effective_pass = record.passed and not violations
    else:
        effective_pass = record.passed and not receipt_vetoed

    return InvariantResult(
        passed=effective_pass,
        violations=violations,
        receipt_vetoed=receipt_vetoed,
    )
