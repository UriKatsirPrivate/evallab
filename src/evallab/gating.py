"""Statistical regression gating: cluster bootstrap, exact McNemar, pass^k."""

from __future__ import annotations

import math
import random
from collections import defaultdict

from evallab.invariants import evaluate_record, is_schema_violation
from evallab.schemas import (
    CaseComparison,
    EvalRecord,
    GateConfig,
    GateReport,
    SchemaBreakageDiff,
    ToolCallBreakageDiff,
)


def exact_mcnemar_p_value(b_improved: int, c_regressed: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant case pairs."""
    n = b_improved + c_regressed
    if n == 0:
        return 1.0
    k = min(b_improved, c_regressed)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (0 <= p <= 100) over a non-empty list."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])


def _cluster_bootstrap_delta_ci(
    cluster_deltas: list[list[float]],
    *,
    alpha: float,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    """Paired bootstrap CI resampling whole clusters (group_id) with replacement."""
    if not cluster_deltas:
        return 0.0, 0.0
    rng = random.Random(seed)
    n_clusters = len(cluster_deltas)
    means: list[float] = []
    for _ in range(samples):
        total = 0.0
        count = 0
        for _ in range(n_clusters):
            cluster = cluster_deltas[rng.randrange(n_clusters)]
            total += sum(cluster)
            count += len(cluster)
        means.append(total / count if count else 0.0)
    means.sort()
    low_idx = max(0, min(samples - 1, int(math.floor((alpha / 2.0) * samples))))
    high_idx = max(0, min(samples - 1, int(math.ceil((1.0 - alpha / 2.0) * samples)) - 1))
    return means[low_idx], means[high_idx]


def gate(
    baseline: list[EvalRecord],
    candidate: list[EvalRecord],
    config: GateConfig | None = None,
) -> GateReport:
    """Compare baseline vs. candidate runs and emit a SHIP or HOLD verdict."""
    cfg = config or GateConfig()

    base_by_case: dict[str, list[EvalRecord]] = defaultdict(list)
    cand_by_case: dict[str, list[EvalRecord]] = defaultdict(list)
    for rec in baseline:
        base_by_case[rec.case_id].append(rec)
    for rec in candidate:
        cand_by_case[rec.case_id].append(rec)

    common_cases = sorted(set(base_by_case) & set(cand_by_case))
    if not common_cases:
        raise ValueError("No overlapping case_id entries between baseline and candidate.")

    case_comparisons: list[CaseComparison] = []
    schema_breakages: list[SchemaBreakageDiff] = []
    tool_call_breakages: list[ToolCallBreakageDiff] = []
    clusters: dict[str, list[float]] = defaultdict(list)

    b_improved = 0
    c_regressed = 0
    cand_invariant_failures = 0
    cand_receipt_vetoes = 0

    base_costs: list[float] = []
    cand_costs: list[float] = []
    base_latencies: list[float] = []
    cand_latencies: list[float] = []

    for cid in common_cases:
        b_recs = sorted(base_by_case[cid], key=lambda r: r.run_index)
        c_recs = sorted(cand_by_case[cid], key=lambda r: r.run_index)
        group_id = c_recs[0].cluster_key

        b_outcomes: list[bool] = []
        b_lats: list[float] = []
        b_schema_viols: set[str] = set()
        b_schema_clean = 0
        has_schema_contract = False
        for r in b_recs:
            if r.require_valid_json or r.expected_json_keys or r.expected_json_types:
                has_schema_contract = True
            res = evaluate_record(
                r,
                strict_conjunction=cfg.strict_conjunction,
                require_receipt_grounding=cfg.require_receipt_grounding,
            )
            b_outcomes.append(res.passed)
            sv = [v for v in res.violations if is_schema_violation(v)]
            b_schema_viols.update(sv)
            if not sv:
                b_schema_clean += 1
            if r.cost_usd is not None:
                base_costs.append(r.cost_usd)
            if r.latency_ms is not None:
                base_latencies.append(r.latency_ms)
                b_lats.append(r.latency_ms)

        c_outcomes: list[bool] = []
        c_lats: list[float] = []
        c_violations: list[str] = []
        c_schema_viols: set[str] = set()
        c_schema_clean = 0
        c_vetoes = 0
        for r in c_recs:
            if r.require_valid_json or r.expected_json_keys or r.expected_json_types:
                has_schema_contract = True
            res = evaluate_record(
                r,
                strict_conjunction=cfg.strict_conjunction,
                require_receipt_grounding=cfg.require_receipt_grounding,
            )
            c_outcomes.append(res.passed)
            if res.violations:
                cand_invariant_failures += 1
                c_violations.extend(res.violations)
            sv = [v for v in res.violations if is_schema_violation(v)]
            c_schema_viols.update(sv)
            if not sv:
                c_schema_clean += 1
            if res.receipt_vetoed:
                cand_receipt_vetoes += 1
                c_vetoes += 1
            if r.cost_usd is not None:
                cand_costs.append(r.cost_usd)
            if r.latency_ms is not None:
                cand_latencies.append(r.latency_ms)
                c_lats.append(r.latency_ms)

        b_valid_json_rate = b_schema_clean / len(b_recs)
        c_valid_json_rate = c_schema_clean / len(c_recs)
        new_schema_viols = sorted(c_schema_viols - b_schema_viols)
        if has_schema_contract and (
            new_schema_viols or c_valid_json_rate < b_valid_json_rate
        ):
            schema_breakages.append(
                SchemaBreakageDiff(
                    case_id=cid,
                    group_id=group_id,
                    baseline_valid_json_rate=round(b_valid_json_rate, 4),
                    candidate_valid_json_rate=round(c_valid_json_rate, 4),
                    new_schema_violations=new_schema_viols or sorted(c_schema_viols),
                )
            )

        baseline_tools = sorted({rec_t.tool_name for r in b_recs for rec_t in r.receipts if rec_t.ok})
        candidate_tools = sorted({rec_t.tool_name for r in c_recs for rec_t in r.receipts if rec_t.ok})
        dropped_tools = sorted(set(baseline_tools) - set(candidate_tools))
        added_tools = sorted(set(candidate_tools) - set(baseline_tools))
        missing_req_tools = sorted(
            {
                v.removeprefix("missing_required_tool:")
                for v in c_violations
                if v.startswith("missing_required_tool:")
            }
        )
        forbidden_called = sorted(
            {
                rec_t.tool_name
                for r in c_recs
                for rec_t in r.receipts
                if rec_t.tool_name in set(r.forbidden_tools)
            }
        )
        failed_tools = sorted(
            {rec_t.tool_name for r in c_recs for rec_t in r.receipts if not rec_t.ok}
        )
        if dropped_tools or missing_req_tools or forbidden_called or failed_tools:
            tool_call_breakages.append(
                ToolCallBreakageDiff(
                    case_id=cid,
                    group_id=group_id,
                    baseline_tools=baseline_tools,
                    candidate_tools=candidate_tools,
                    dropped_tools=dropped_tools,
                    added_tools=added_tools,
                    missing_required_tools=missing_req_tools,
                    forbidden_tools_called=forbidden_called,
                    failed_tools=failed_tools,
                )
            )

        b_rate = sum(b_outcomes) / len(b_outcomes)
        c_rate = sum(c_outcomes) / len(c_outcomes)
        b_maj = b_rate >= 0.5
        c_maj = c_rate >= 0.5

        if not b_maj and c_maj:
            b_improved += 1
            direction = "improved"
        elif b_maj and not c_maj:
            c_regressed += 1
            direction = "regressed"
        elif c_rate > b_rate:
            direction = "improved"
        elif c_rate < b_rate:
            direction = "regressed"
        else:
            direction = "unchanged"

        clusters[group_id].append(c_rate - b_rate)
        case_comparisons.append(
            CaseComparison(
                case_id=cid,
                group_id=group_id,
                baseline_pass_rate=round(b_rate, 4),
                candidate_pass_rate=round(c_rate, 4),
                baseline_pass_all_k=all(b_outcomes),
                candidate_pass_all_k=all(c_outcomes),
                baseline_pass_any_k=any(b_outcomes),
                candidate_pass_any_k=any(c_outcomes),
                baseline_mean_latency_ms=(
                    round(sum(b_lats) / len(b_lats), 2) if b_lats else None
                ),
                candidate_mean_latency_ms=(
                    round(sum(c_lats) / len(c_lats), 2) if c_lats else None
                ),
                candidate_violations=sorted(set(c_violations)),
                candidate_receipt_vetoes=c_vetoes,
                direction=direction,
            )
        )

    n_cases = len(case_comparisons)
    base_pass_rate = sum(c.baseline_pass_rate for c in case_comparisons) / n_cases
    cand_pass_rate = sum(c.candidate_pass_rate for c in case_comparisons) / n_cases
    delta = cand_pass_rate - base_pass_rate

    ci_low, ci_high = _cluster_bootstrap_delta_ci(
        list(clusters.values()),
        alpha=cfg.alpha,
        samples=cfg.bootstrap_samples,
        seed=cfg.seed,
    )
    p_val = exact_mcnemar_p_value(b_improved, c_regressed)

    base_pass_at_k = sum(c.baseline_pass_any_k for c in case_comparisons) / n_cases
    cand_pass_at_k = sum(c.candidate_pass_any_k for c in case_comparisons) / n_cases
    base_pass_all_k = sum(c.baseline_pass_all_k for c in case_comparisons) / n_cases
    cand_pass_all_k = sum(c.candidate_pass_all_k for c in case_comparisons) / n_cases

    base_mean_cost = sum(base_costs) / len(base_costs) if base_costs else None
    cand_mean_cost = sum(cand_costs) / len(cand_costs) if cand_costs else None

    base_mean_lat = sum(base_latencies) / len(base_latencies) if base_latencies else None
    cand_mean_lat = sum(cand_latencies) / len(cand_latencies) if cand_latencies else None
    base_p95_lat = _percentile(base_latencies, 95.0) if base_latencies else None
    cand_p95_lat = _percentile(cand_latencies, 95.0) if cand_latencies else None
    lat_delta_ms = (
        cand_mean_lat - base_mean_lat
        if base_mean_lat is not None and cand_mean_lat is not None
        else None
    )
    lat_delta_ratio = (
        lat_delta_ms / base_mean_lat
        if lat_delta_ms is not None and base_mean_lat
        else None
    )

    reasons: list[str] = []
    if cand_invariant_failures > cfg.max_hard_invariant_failures:
        reasons.append(
            f"Hard invariant/receipt violations ({cand_invariant_failures}) exceeded cap "
            f"({cfg.max_hard_invariant_failures})."
        )
    if delta < cfg.min_delta:
        reasons.append(
            f"Pass-rate delta ({delta:+.3f}) fell below min_delta ({cfg.min_delta:+.3f})."
        )
    if ci_low < cfg.max_regression_ci_low:
        reasons.append(
            f"Clustered bootstrap CI lower bound ({ci_low:+.3f}) crossed regression floor "
            f"({cfg.max_regression_ci_low:+.3f})."
        )
    if c_regressed > b_improved and p_val < cfg.alpha:
        reasons.append(
            f"Exact McNemar detected significant net regression "
            f"({c_regressed} regressed vs {b_improved} improved, p={p_val:.4f})."
        )
    if (
        cfg.max_cost_increase_ratio is not None
        and base_mean_cost
        and cand_mean_cost is not None
    ):
        ratio = (cand_mean_cost - base_mean_cost) / base_mean_cost
        if ratio > cfg.max_cost_increase_ratio:
            reasons.append(
                f"Mean cost increased by {ratio:.1%}, exceeding limit "
                f"({cfg.max_cost_increase_ratio:.1%})."
            )
    if (
        cfg.max_latency_increase_ratio is not None
        and lat_delta_ratio is not None
        and lat_delta_ratio > cfg.max_latency_increase_ratio
    ):
        reasons.append(
            f"Mean latency increased by {lat_delta_ratio:.1%} "
            f"({base_mean_lat:.0f}ms → {cand_mean_lat:.0f}ms), exceeding limit "
            f"({cfg.max_latency_increase_ratio:.1%})."
        )
    if (
        cfg.max_p95_latency_ms is not None
        and cand_p95_lat is not None
        and cand_p95_lat > cfg.max_p95_latency_ms
    ):
        reasons.append(
            f"Candidate p95 latency ({cand_p95_lat:.0f}ms) exceeded limit "
            f"({cfg.max_p95_latency_ms:.0f}ms)."
        )

    verdict = "HOLD" if reasons else "SHIP"
    if not reasons:
        reasons.append("Candidate cleared statistical gate and all hard invariants.")

    return GateReport(
        verdict=verdict,
        reasons=reasons,
        case_count=n_cases,
        cluster_count=len(clusters),
        baseline_pass_rate=round(base_pass_rate, 4),
        candidate_pass_rate=round(cand_pass_rate, 4),
        delta_pass_rate=round(delta, 4),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        mcnemar_b_improved=b_improved,
        mcnemar_c_regressed=c_regressed,
        mcnemar_p_value=round(p_val, 6),
        baseline_pass_at_k=round(base_pass_at_k, 4),
        candidate_pass_at_k=round(cand_pass_at_k, 4),
        baseline_pass_all_k=round(base_pass_all_k, 4),
        candidate_pass_all_k=round(cand_pass_all_k, 4),
        candidate_hard_invariant_failures=cand_invariant_failures,
        candidate_receipt_vetoes=cand_receipt_vetoes,
        schema_breakage_count=len(schema_breakages),
        tool_call_breakage_count=len(tool_call_breakages),
        schema_breakages=schema_breakages,
        tool_call_breakages=tool_call_breakages,
        baseline_mean_cost_usd=round(base_mean_cost, 6) if base_mean_cost is not None else None,
        candidate_mean_cost_usd=round(cand_mean_cost, 6) if cand_mean_cost is not None else None,
        baseline_mean_latency_ms=round(base_mean_lat, 2) if base_mean_lat is not None else None,
        candidate_mean_latency_ms=round(cand_mean_lat, 2) if cand_mean_lat is not None else None,
        baseline_p95_latency_ms=round(base_p95_lat, 2) if base_p95_lat is not None else None,
        candidate_p95_latency_ms=round(cand_p95_lat, 2) if cand_p95_lat is not None else None,
        latency_delta_ms=round(lat_delta_ms, 2) if lat_delta_ms is not None else None,
        latency_delta_ratio=round(lat_delta_ratio, 4) if lat_delta_ratio is not None else None,
        cases=case_comparisons,
    )
