"""Pytest plugin for evallab (`pytest11` entry point).

Auto-loaded when `evallab` is installed. Provides:
- `evallab_gate` fixture (`assert_ship`, `compare`)
- `evallab_calibrate` fixture (`assert_calibrated`, `audit`)
- `evallab_assert_invariants` fixture (single-record deterministic/receipt assertions)
- CLI options: `--evallab-report-dir`, `--evallab-min-delta`, `--evallab-max-latency-ratio`, `--evallab-seed`
- `@pytest.mark.evallab` marker and compact terminal summary
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

import pytest
from pydantic import BaseModel

from evallab._utils import sanitize_terminal_text
from evallab.calibration import calibrate as run_calibrate
from evallab.gating import gate as run_gate
from evallab.invariants import evaluate_record
from evallab.io import load_jsonl, safe_child_path, safe_slug
from evallab.report import (
    render_calibration_html,
    render_calibration_markdown,
    render_gate_html,
    render_gate_markdown,
)
from evallab.schemas import (
    CalibrationConfig,
    CalibrationReport,
    CalibrationSample,
    EvalRecord,
    GateConfig,
    GateReport,
    InvariantResult,
    PairwiseFlipSample,
)

_TModel = TypeVar("_TModel", bound=BaseModel)
_RECORDER_KEY = pytest.StashKey[list[str]]()

_safe_slug = safe_slug
_safe_child_path = safe_child_path


class InvariantAsserter(Protocol):
    """Callable returned by the ``evallab_assert_invariants`` pytest fixture."""

    def __call__(
        self,
        record: EvalRecord,
        *,
        strict_conjunction: bool = True,
        require_receipt_grounding: bool = True,
    ) -> InvariantResult: ...


def _coerce_models(
    source: Sequence[_TModel] | Path | str,
    model_cls: type[_TModel],
) -> list[_TModel]:
    if isinstance(source, (str, Path)):
        return load_jsonl(Path(source), model_cls)
    return list(source)


def _write_report_artifacts(
    report_dir: Path | None,
    label: str,
    suffix: str,
    html_content: str,
    report: BaseModel,
) -> None:
    if report_dir is None:
        return
    report_dir.mkdir(parents=True, exist_ok=True)
    slug = safe_slug(label)
    safe_child_path(report_dir, f"{slug}_{suffix}.html").write_text(
        html_content, encoding="utf-8"
    )
    safe_child_path(report_dir, f"{slug}_{suffix}.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("evallab", "Statistical LLM regression gating and judge calibration")
    group.addoption(
        "--evallab-report-dir",
        action="store",
        default=None,
        help="Optional directory to write evallab HTML and JSON reports for pytest assertions.",
    )
    group.addoption(
        "--evallab-min-delta",
        action="store",
        type=float,
        default=None,
        help="Override GateConfig.min_delta for evallab_gate assertions.",
    )
    group.addoption(
        "--evallab-max-latency-ratio",
        action="store",
        type=float,
        default=None,
        help="Override GateConfig.max_latency_increase_ratio for evallab_gate assertions.",
    )
    group.addoption(
        "--evallab-seed",
        action="store",
        type=int,
        default=None,
        help="Override GateConfig.seed for deterministic bootstrap CIs.",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "evallab: statistical LLM regression gate or judge calibration test.",
    )
    config.stash[_RECORDER_KEY] = []


def pytest_terminal_summary(
    terminalreporter: Any,
    exitstatus: int,
    config: pytest.Config,
) -> None:
    entries = config.stash.get(_RECORDER_KEY, [])
    if not entries:
        return
    terminalreporter.write_sep("=", "evallab summary")
    for line in entries:
        terminalreporter.write_line(line)


@dataclass
class EvalLabGateHelper:
    """Fixture helper returned by `evallab_gate`."""

    default_name: str
    report_dir: Path | None = None
    min_delta_override: float | None = None
    max_latency_ratio_override: float | None = None
    seed_override: int | None = None
    _recorder: list[str] = field(default_factory=list)

    def _effective_config(self, config: GateConfig | None) -> GateConfig:
        base = config or GateConfig()
        updates: dict[str, Any] = {}
        if self.min_delta_override is not None:
            updates["min_delta"] = self.min_delta_override
        if self.max_latency_ratio_override is not None:
            updates["max_latency_increase_ratio"] = self.max_latency_ratio_override
        if self.seed_override is not None:
            updates["seed"] = self.seed_override
        if not updates:
            return base
        return GateConfig.model_validate({**base.model_dump(), **updates})

    def compare(
        self,
        baseline: list[EvalRecord] | Path | str,
        candidate: list[EvalRecord] | Path | str,
        config: GateConfig | None = None,
        *,
        name: str | None = None,
    ) -> GateReport:
        """Evaluate baseline vs. candidate and return GateReport without failing the test."""
        label = name or self.default_name
        report = run_gate(
            _coerce_models(baseline, EvalRecord),
            _coerce_models(candidate, EvalRecord),
            self._effective_config(config),
        )
        _write_report_artifacts(
            self.report_dir,
            label,
            "gate",
            render_gate_html(report),
            report,
        )
        lat_txt = (
            f", latency {report.latency_delta_ratio:+.1%}"
            if report.latency_delta_ratio is not None
            else ""
        )
        safe_label = sanitize_terminal_text(label)
        self._recorder.append(
            f"gate [{safe_label}]: {report.verdict} "
            f"({report.baseline_pass_rate:.1%} -> {report.candidate_pass_rate:.1%}, "
            f"delta {report.delta_pass_rate:+.1%}, "
            f"vetoes={report.candidate_receipt_vetoes}, "
            f"schema_brk={report.schema_breakage_count}, "
            f"tool_brk={report.tool_call_breakage_count}{lat_txt})"
        )
        return report

    def assert_ship(
        self,
        baseline: list[EvalRecord] | Path | str,
        candidate: list[EvalRecord] | Path | str,
        config: GateConfig | None = None,
        *,
        name: str | None = None,
    ) -> GateReport:
        """Run `evallab.gate()` and fail the pytest case with a Markdown diff if verdict != SHIP."""
        report = self.compare(baseline, candidate, config=config, name=name)
        if report.verdict != "SHIP":
            pytest.fail(
                "evallab regression gate returned HOLD:\n\n" + render_gate_markdown(report),
                pytrace=False,
            )
        return report


@dataclass
class EvalLabCalibrateHelper:
    """Fixture helper returned by `evallab_calibrate`."""

    default_name: str
    report_dir: Path | None = None
    _recorder: list[str] = field(default_factory=list)

    def audit(
        self,
        samples: list[CalibrationSample] | Path | str,
        *,
        pairwise_flips: list[PairwiseFlipSample] | Path | str | None = None,
        config: CalibrationConfig | None = None,
        name: str | None = None,
    ) -> CalibrationReport:
        """Run `evallab.calibrate()` and return CalibrationReport without failing the test."""
        label = name or self.default_name
        coerced_flips = (
            _coerce_models(pairwise_flips, PairwiseFlipSample)
            if pairwise_flips is not None
            else None
        )
        report = run_calibrate(
            _coerce_models(samples, CalibrationSample),
            pairwise_flips=coerced_flips,
            config=config,
        )
        _write_report_artifacts(
            self.report_dir,
            label,
            "calibration",
            render_calibration_html(report),
            report,
        )
        status = "CALIBRATED" if report.calibrated else "UNCALIBRATED"
        safe_label = sanitize_terminal_text(label)
        safe_judge = sanitize_terminal_text(report.judge_model)
        self._recorder.append(
            f"calibrate [{safe_label}]: {status} "
            f"(judge={safe_judge}, kappa={report.cohens_kappa:.3f}, "
            f"FPR={report.fpr:.1%}, FNR={report.fnr:.1%})"
        )
        return report

    def assert_calibrated(
        self,
        samples: list[CalibrationSample] | Path | str,
        *,
        pairwise_flips: list[PairwiseFlipSample] | Path | str | None = None,
        config: CalibrationConfig | None = None,
        name: str | None = None,
    ) -> CalibrationReport:
        """Run `evallab.calibrate()` and fail the pytest case if the judge is UNCALIBRATED."""
        report = self.audit(
            samples,
            pairwise_flips=pairwise_flips,
            config=config,
            name=name,
        )
        if not report.calibrated:
            pytest.fail(
                "evallab judge calibration failed (UNCALIBRATED):\n\n"
                + render_calibration_markdown(report),
                pytrace=False,
            )
        return report


@pytest.fixture
def evallab_gate(request: pytest.FixtureRequest) -> EvalLabGateHelper:
    """Pytest fixture for asserting statistical SHIP verdicts with optional HTML/JSON export."""
    raw_dir = request.config.getoption("--evallab-report-dir")
    return EvalLabGateHelper(
        default_name=request.node.name,
        report_dir=Path(raw_dir) if raw_dir else None,
        min_delta_override=request.config.getoption("--evallab-min-delta"),
        max_latency_ratio_override=request.config.getoption("--evallab-max-latency-ratio"),
        seed_override=request.config.getoption("--evallab-seed"),
        _recorder=request.config.stash[_RECORDER_KEY],
    )


@pytest.fixture
def evallab_calibrate(request: pytest.FixtureRequest) -> EvalLabCalibrateHelper:
    """Pytest fixture for asserting LLM-judge calibration thresholds."""
    raw_dir = request.config.getoption("--evallab-report-dir")
    return EvalLabCalibrateHelper(
        default_name=request.node.name,
        report_dir=Path(raw_dir) if raw_dir else None,
        _recorder=request.config.stash[_RECORDER_KEY],
    )


@pytest.fixture
def evallab_assert_invariants() -> InvariantAsserter:
    """Pytest fixture returning a helper that asserts deterministic invariants & receipt grounding.

    Calls ``evaluate_record(record, strict_conjunction=..., require_receipt_grounding=...)``
    and fails the test via ``pytest.fail`` with sanitized violation diagnostics if ``passed`` is False.
    """

    def _assert(
        record: EvalRecord,
        *,
        strict_conjunction: bool = True,
        require_receipt_grounding: bool = True,
    ) -> InvariantResult:
        res = evaluate_record(
            record,
            strict_conjunction=strict_conjunction,
            require_receipt_grounding=require_receipt_grounding,
        )
        if not res.passed:
            safe_case = sanitize_terminal_text(record.case_id)
            safe_viols = ", ".join(sanitize_terminal_text(v) for v in res.violations)
            pytest.fail(
                f"evallab invariant check failed for case '{safe_case}' "
                f"(receipt_vetoed={res.receipt_vetoed}): {safe_viols or 'base passed=False'}",
                pytrace=False,
            )
        return res

    return _assert
