"""Pydantic v2 data contracts for regression gating and judge calibration."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


JsonTypeName = Literal["str", "int", "float", "number", "bool", "list", "dict"]


class _ContractFields(BaseModel):
    """Shared deterministic invariant and schema contract fields."""

    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    required_substrings: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    require_valid_json: bool = False
    expected_json_keys: list[str] = Field(default_factory=list)
    expected_json_types: dict[str, JsonTypeName] = Field(default_factory=dict)

    @property
    def has_schema_contract(self) -> bool:
        """Return True if any JSON validity, key, or type contract is declared."""
        return (
            self.require_valid_json
            or bool(self.expected_json_keys)
            or bool(self.expected_json_types)
        )


class ToolReceipt(BaseModel):
    """Ground-truth execution record emitted by a tool call during a run."""

    receipt_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    ok: bool = True
    output_excerpt: str = ""
    latency_ms: float | None = Field(default=None, ge=0.0)


class EvalRecord(_ContractFields):
    """One execution trial of a case under a baseline or candidate target."""

    case_id: str = Field(min_length=1)
    group_id: str | None = None
    run_index: int = Field(default=0, ge=0)
    passed: bool
    output_text: str = ""
    cited_receipt_ids: list[str] = Field(default_factory=list)
    receipts: list[ToolReceipt] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0.0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    output_tokens: int | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def cluster_key(self) -> str:
        return self.group_id or self.case_id


class ToolFixture(BaseModel):
    """Deterministic simulated tool response used by `evallab run`."""

    receipt_id: str = Field(min_length=1)
    ok: bool = True
    response: dict[str, Any] = Field(default_factory=dict)


class EvalCase(_ContractFields):
    """One benchmark case executed by `evallab run` to produce EvalRecord trials."""

    case_id: str = Field(min_length=1)
    group_id: str | None = None
    persona: Literal["standard", "novice", "skeptical", "confused"] = "standard"
    prompt: str = Field(min_length=1)
    rubric: str = ""
    tool_fixtures: dict[str, ToolFixture] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SchemaBreakageDiff(BaseModel):
    """Schema or JSON contract regressions introduced by the candidate."""

    case_id: str
    group_id: str
    baseline_valid_json_rate: float
    candidate_valid_json_rate: float
    new_schema_violations: list[str] = Field(default_factory=list)


class ToolCallBreakageDiff(BaseModel):
    """Tool-calling contract regressions introduced by the candidate."""

    case_id: str
    group_id: str
    baseline_tools: list[str] = Field(default_factory=list)
    candidate_tools: list[str] = Field(default_factory=list)
    dropped_tools: list[str] = Field(default_factory=list)
    added_tools: list[str] = Field(default_factory=list)
    missing_required_tools: list[str] = Field(default_factory=list)
    forbidden_tools_called: list[str] = Field(default_factory=list)
    failed_tools: list[str] = Field(default_factory=list)


class InvariantResult(BaseModel):
    """Result of deterministic hard-invariant and receipt checks for one record."""

    passed: bool
    violations: list[str] = Field(default_factory=list)
    receipt_vetoed: bool = False


class GateConfig(BaseModel):
    """Release-gate thresholds for baseline vs. candidate comparison."""

    min_delta: float = Field(default=0.0, ge=-1.0, le=1.0)
    max_regression_ci_low: float = Field(default=-0.02, ge=-1.0, le=1.0)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    bootstrap_samples: int = Field(default=2000, ge=100, le=50000)
    seed: int = 42
    strict_conjunction: bool = True
    require_receipt_grounding: bool = True
    max_hard_invariant_failures: int = Field(default=0, ge=0)
    max_cost_increase_ratio: float | None = Field(default=None, ge=0.0)
    max_latency_increase_ratio: float | None = Field(default=None, ge=0.0)
    max_p95_latency_ms: float | None = Field(default=None, gt=0.0)


class CaseComparison(BaseModel):
    """Per-case summary across baseline and candidate runs."""

    case_id: str
    group_id: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    baseline_pass_all_k: bool
    candidate_pass_all_k: bool
    baseline_pass_any_k: bool
    candidate_pass_any_k: bool
    baseline_mean_latency_ms: float | None = None
    candidate_mean_latency_ms: float | None = None
    candidate_violations: list[str] = Field(default_factory=list)
    candidate_receipt_vetoes: int = 0
    direction: Literal["improved", "regressed", "unchanged"]


class GateReport(BaseModel):
    """Statistical release-gate verdict and supporting diagnostics."""

    verdict: Literal["SHIP", "HOLD"]
    reasons: list[str]
    case_count: int
    cluster_count: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    delta_pass_rate: float
    ci_low: float
    ci_high: float
    mcnemar_b_improved: int
    mcnemar_c_regressed: int
    mcnemar_p_value: float
    baseline_pass_at_k: float
    candidate_pass_at_k: float
    baseline_pass_all_k: float
    candidate_pass_all_k: float
    candidate_hard_invariant_failures: int
    candidate_receipt_vetoes: int
    schema_breakage_count: int = 0
    tool_call_breakage_count: int = 0
    schema_breakages: list[SchemaBreakageDiff] = Field(default_factory=list)
    tool_call_breakages: list[ToolCallBreakageDiff] = Field(default_factory=list)
    baseline_mean_cost_usd: float | None = None
    candidate_mean_cost_usd: float | None = None
    baseline_mean_latency_ms: float | None = None
    candidate_mean_latency_ms: float | None = None
    baseline_p95_latency_ms: float | None = None
    candidate_p95_latency_ms: float | None = None
    latency_delta_ms: float | None = None
    latency_delta_ratio: float | None = None
    cases: list[CaseComparison] = Field(default_factory=list)


class CalibrationSample(BaseModel):
    """One human-labeled example evaluated by an LLM judge."""

    case_id: str = Field(min_length=1)
    human_pass: bool
    judge_pass: bool
    judge_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    output_tokens: int | None = Field(default=None, ge=0)
    judge_model: str = "unknown"
    metadata: dict[str, Any] = Field(default_factory=dict)


class PairwiseFlipSample(BaseModel):
    """Optional A/B vs. B/A presentation-order probe for position-bias measurement.

    ``winner_ba`` must already be inverted back into the original (A, B) candidate
    identities rather than the raw slot letter returned by the swapped (B, A) call.
    """

    case_id: str = Field(min_length=1)
    winner_ab: Literal["A", "B", "tie"]
    winner_ba: Literal["A", "B", "tie"] = Field(
        description="Winner under swapped (B, A) presentation, mapped back to original A/B candidate IDs."
    )

    @property
    def is_flip(self) -> bool:
        """Return True when non-tie winners contradict under A/B vs. B/A order swap."""
        return (
            self.winner_ab != "tie"
            and self.winner_ba != "tie"
            and self.winner_ab != self.winner_ba
        )


class CalibrationConfig(BaseModel):
    """Thresholds for declaring an LLM judge calibrated enough to trust."""

    min_kappa: float = Field(default=0.70, ge=-1.0, le=1.0)
    max_fpr: float = Field(default=0.15, ge=0.0, le=1.0)
    max_fnr: float = Field(default=0.15, ge=0.0, le=1.0)
    max_position_flip_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    ece_bins: int = Field(default=10, ge=2, le=50)


class CalibrationReport(BaseModel):
    """Judge bias and calibration diagnostics against human ground truth."""

    calibrated: bool
    reasons: list[str]
    judge_model: str
    sample_count: int
    tp: int
    fp: int
    tn: int
    fn: int
    agreement_rate: float
    cohens_kappa: float
    tpr: float
    tnr: float
    fpr: float
    fnr: float
    human_pass_rate: float
    raw_judge_pass_rate: float
    rogan_gladen_pass_rate: float | None
    ece: float | None = None
    position_probe_count: int = 0
    position_flip_rate: float | None = None
    verbosity_fp_mean_tokens: float | None = None
    verbosity_tn_mean_tokens: float | None = None
    verbosity_bias_ratio: float | None = None
