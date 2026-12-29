"""Statistical regression gating: cluster bootstrap, exact McNemar, pass^k."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import random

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
    """Exact two-sided binomial McNemar p-value on discordant case pairs.

    Computed in log-space via ``math.lgamma`` so arbitrary ``n`` never overflows IEEE 754 float.
    """
    n = b_improved + c_regressed
    if n == 0:
        return 1.0
    k = min(b_improved, c_regressed)
    log_n_fact = math.lgamma(n + 1)
    log_two_n = n * math.log(2.0)
    tail = sum(
        math.exp(log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_two_n)
        for i in range(k + 1)
    )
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
    cluster_stats = [(sum(c), len(c)) for c in cluster_deltas]
    n_clusters = len(cluster_stats)
    means: list[float] = []
    for _ in range(samples):
        total = 0.0
        count = 0
        for _ in range(n_clusters):
            c_sum, c_len = cluster_stats[rng.randrange(n_clusters)]
            total += c_sum
            count += c_len
        means.append(total / count if count else 0.0)
    means.sort()
    low_idx = max(0, min(samples - 1, int(math.floor((alpha / 2.0) * samples))))
    high_idx = max(0, min(samples - 1, int(math.ceil((1.0 - alpha / 2.0) * samples)) - 1))
    return means[low_idx], means[high_idx]


@dataclass
class _CaseEvalStats:
    outcomes: list[bool] = field(default_factory=list)
    latencies: list[float] = field(default_factory=list)
    costs: list[float] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    schema_violations: set[str] = field(default_factory=set)
    schema_clean: int = 0
    invariant_failures: int = 0
    receipt_vetoes: int = 0
    has_schema_contract: bool = False

    @property
    def pass_rate(self) -> float:
        return sum(self.outcomes) / len(self.outcomes)

    @property
    def valid_json_rate(self) -> float:
        return self.schema_clean / len(self.outcomes)


def _evaluate_case_runs(records: list[EvalRecord], cfg: GateConfig) -> _CaseEvalStats:
    stats = _CaseEvalStats()
    for r in records:
        if r.has_schema_contract:
            stats.has_schema_contract = True
        res = evaluate_record(
            r,
            strict_conjunction=cfg.strict_conjunction,
            require_receipt_grounding=cfg.require_receipt_grounding,
        )
        stats.outcomes.append(res.passed)
        if res.violations:
            stats.invariant_failures += 1
            stats.violations.extend(res.violations)
        sv = [v for v in res.violations if is_schema_violation(v)]
        stats.schema_violations.update(sv)
        if not sv:
            stats.schema_clean += 1
        if res.receipt_vetoed:
            stats.receipt_vetoes += 1
        if r.cost_usd is not None:
            stats.costs.append(r.cost_usd)
        if r.latency_ms is not None:
            stats.latencies.append(r.latency_ms)
    return stats


def _build_schema_breakage(
    cid: str,
    group_id: str,
    base: _CaseEvalStats,
    cand: _CaseEvalStats,
) -> SchemaBreakageDiff | None:
    if not (base.has_schema_contract or cand.has_schema_contract):
        return None
    b_valid = base.valid_json_rate
    c_valid = cand.valid_json_rate
    new_viols = sorted(cand.schema_violations - base.schema_violations)
    if not (new_viols or c_valid < b_valid):
        return None
    return SchemaBreakageDiff(
        case_id=cid,
        group_id=group_id,
        baseline_valid_json_rate=round(b_valid, 4),
        candidate_valid_json_rate=round(c_valid, 4),
        new_schema_violations=new_viols or sorted(cand.schema_violations),
    )


def _build_tool_call_breakage(
    cid: str,
    group_id: str,
    b_recs: list[EvalRecord],
    c_recs: list[EvalRecord],
    cand_violations: list[str],
) -> ToolCallBreakageDiff | None:
    base_tool_set = {rec_t.tool_name for r in b_recs for rec_t in r.receipts if rec_t.ok}
    cand_tool_set = {rec_t.tool_name for r in c_recs for rec_t in r.receipts if rec_t.ok}
    dropped_tools = sorted(base_tool_set - cand_tool_set)
    added_tools = sorted(cand_tool_set - base_tool_set)
    missing_req_tools = sorted(
        {
            v.removeprefix("missing_required_tool:")
            for v in cand_violations
            if v.startswith("missing_required_tool:")
        }
    )
    forbidden_called_set: set[str] = set()
    failed_tools_set: set[str] = set()
    for r in c_recs:
        forbidden_set = set(r.forbidden_tools)
        for rec_t in r.receipts:
            if rec_t.tool_name in forbidden_set:
                forbidden_called_set.add(rec_t.tool_name)
            if not rec_t.ok:
                failed_tools_set.add(rec_t.tool_name)
    forbidden_called = sorted(forbidden_called_set)
    failed_tools = sorted(failed_tools_set)
    if not (dropped_tools or missing_req_tools or forbidden_called or failed_tools):
        return None
    return ToolCallBreakageDiff(
        case_id=cid,
        group_id=group_id,
        baseline_tools=sorted(base_tool_set),
        candidate_tools=sorted(cand_tool_set),
        dropped_tools=dropped_tools,
        added_tools=added_tools,
        missing_required_tools=missing_req_tools,
        forbidden_tools_called=forbidden_called,
        failed_tools=failed_tools,
    )


def _majority_outcome(rate: float) -> bool | None:
    """Symmetric strict majority: True if > 0.5, False if < 0.5, None on exact 50/50 tie."""
    if rate > 0.5:
        return True
    if rate < 0.5:
        return False
    return None


def _evaluate_gate_reasons(
    cfg: GateConfig,
    *,
    cand_invariant_failures: int,
    delta: float,
    ci_low: float,
    b_improved: int,
    c_regressed: int,
    p_val: float,
    base_mean_cost: float | None,
    cand_mean_cost: float | None,
    base_mean_lat: float | None,
    cand_mean_lat: float | None,
    lat_delta_ratio: float | None,
    cand_p95_lat: float | None,
) -> list[str]:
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
    return reasons


def gate(
    baseline: list[EvalRecord],
    candidate: list[EvalRecord],
    config: GateConfig | None = None,
) -> GateReport:
    """Compare baseline vs. candidate runs and emit a SHIP or HOLD verdict.

    Records are paired by overlapping ``case_id`` (non-overlapping cases are ignored;
    zero overlapping cases raises ``ValueError``). Exact McNemar counts discordant flips
    using symmetric strict majority (> 0.5 vs. < 0.5, excluding exact 50/50 ties when
    repeats is even), while the cluster bootstrap CI resamples continuous per-case
    pass-rate deltas grouped by ``group_id``.
    """
    cfg = config or GateConfig()

    base_by_case: dict[str, list[EvalRecord]] = defaultdict(list)
    cand_by_case: dict[str, list[EvalRecord]] = defaultdict(list)
    for rec in baseline:
        base_by_case[rec.case_id].append(rec)
    for rec in candidate:
        cand_by_case[rec.case_id].append(rec)

    common_cases = sorted(base_by_case.keys() & cand_by_case.keys())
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

    base_rates: list[float] = []
    cand_rates: list[float] = []
    base_costs: list[float] = []
    cand_costs: list[float] = []
    base_latencies: list[float] = []
    cand_latencies: list[float] = []

    for cid in common_cases:
        b_recs = sorted(base_by_case[cid], key=lambda r: r.run_index)
        c_recs = sorted(cand_by_case[cid], key=lambda r: r.run_index)
        group_id = c_recs[0].cluster_key

        b_stats = _evaluate_case_runs(b_recs, cfg)
        c_stats = _evaluate_case_runs(c_recs, cfg)

        cand_invariant_failures += c_stats.invariant_failures
        cand_receipt_vetoes += c_stats.receipt_vetoes
        base_costs.extend(b_stats.costs)
        cand_costs.extend(c_stats.costs)
        base_latencies.extend(b_stats.latencies)
        cand_latencies.extend(c_stats.latencies)

        schema_diff = _build_schema_breakage(cid, group_id, b_stats, c_stats)
        if schema_diff is not None:
            schema_breakages.append(schema_diff)

        tool_diff = _build_tool_call_breakage(cid, group_id, b_recs, c_recs, c_stats.violations)
        if tool_diff is not None:
            tool_call_breakages.append(tool_diff)

        b_rate = b_stats.pass_rate
        c_rate = c_stats.pass_rate
        base_rates.append(b_rate)
        cand_rates.append(c_rate)

        b_maj = _majority_outcome(b_rate)
        c_maj = _majority_outcome(c_rate)
        if b_maj is False and c_maj is True:
            b_improved += 1
            direction = "improved"
        elif b_maj is True and c_maj is False:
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
                baseline_pass_all_k=all(b_stats.outcomes),
                candidate_pass_all_k=all(c_stats.outcomes),
                baseline_pass_any_k=any(b_stats.outcomes),
                candidate_pass_any_k=any(c_stats.outcomes),
                baseline_mean_latency_ms=(
                    round(sum(b_stats.latencies) / len(b_stats.latencies), 2)
                    if b_stats.latencies
                    else None
                ),
                candidate_mean_latency_ms=(
                    round(sum(c_stats.latencies) / len(c_stats.latencies), 2)
                    if c_stats.latencies
                    else None
                ),
                candidate_violations=sorted(set(c_stats.violations)),
                candidate_receipt_vetoes=c_stats.receipt_vetoes,
                direction=direction,
            )
        )

    n_cases = len(case_comparisons)
    base_pass_rate = sum(base_rates) / n_cases
    cand_pass_rate = sum(cand_rates) / n_cases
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

    reasons = _evaluate_gate_reasons(
        cfg,
        cand_invariant_failures=cand_invariant_failures,
        delta=delta,
        ci_low=ci_low,
        b_improved=b_improved,
        c_regressed=c_regressed,
        p_val=p_val,
        base_mean_cost=base_mean_cost,
        cand_mean_cost=cand_mean_cost,
        base_mean_lat=base_mean_lat,
        cand_mean_lat=cand_mean_lat,
        lat_delta_ratio=lat_delta_ratio,
        cand_p95_lat=cand_p95_lat,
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
