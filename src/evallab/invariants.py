"""Deterministic hard invariants and code-enforced execution-receipt vetoes."""

from __future__ import annotations

import json
from typing import Any

from evallab.schemas import EvalRecord, InvariantResult

SCHEMA_VIOLATION_PREFIXES = (
    "invalid_json_output",
    "json_output_not_object",
    "missing_json_key:",
    "wrong_json_type:",
)


def is_schema_violation(violation: str) -> bool:
    """Return True if a violation string denotes a JSON or schema contract failure."""
    return violation.startswith(SCHEMA_VIOLATION_PREFIXES)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "str":
        return isinstance(value, str)
    if expected == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "float":
        return isinstance(value, float) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "bool":
        return isinstance(value, bool)
    if expected == "list":
        return isinstance(value, list)
    if expected == "dict":
        return isinstance(value, dict)
    return False


def evaluate_record(
    record: EvalRecord,
    *,
    strict_conjunction: bool = True,
    require_receipt_grounding: bool = True,
) -> InvariantResult:
    """Validate deterministic constraints and tool-call execution receipts.

    Under strict conjunction, any single invariant failure or ungrounded receipt
    citation vetoes the run regardless of its upstream judge score.
    Note: `required_tools` and `cited_receipt_ids` require receipts with `ok=True`,
    whereas `forbidden_tools` flags any matching receipt regardless of `ok`.
    """
    violations: list[str] = []
    receipt_vetoed = False

    if record.has_schema_contract:
        try:
            parsed = json.loads(record.output_text, parse_constant=_reject_json_constant)
        except (ValueError, TypeError):
            violations.append("invalid_json_output")
        else:
            if record.expected_json_keys or record.expected_json_types:
                if not isinstance(parsed, dict):
                    violations.append("json_output_not_object")
                else:
                    seen_missing: set[str] = set()
                    for key in record.expected_json_keys:
                        if key not in parsed:
                            seen_missing.add(key)
                            violations.append(f"missing_json_key:{key}")
                    for key, expected_type in record.expected_json_types.items():
                        if key not in parsed:
                            if key not in seen_missing:
                                seen_missing.add(key)
                                violations.append(f"missing_json_key:{key}")
                        elif not _matches_json_type(parsed[key], expected_type):
                            actual = type(parsed[key]).__name__
                            violations.append(f"wrong_json_type:{key}:{expected_type}:{actual}")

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
