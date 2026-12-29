# evallab

Statistical regression gating, code-enforced execution-receipt vetoes, and LLM-judge calibration for AI systems.

Built as a lightweight, zero-SaaS Python library and CLI (`pip install evallab`) so you can:
1. **Gate prompt/model upgrades statistically (`evallab gate`)** — group-clustered paired bootstrap CIs, exact two-sided McNemar's test, `pass@k` / `pass^k` flakiness, strict-conjunction hard invariants, and execution-receipt vetoes that block ungrounded claims.
2. **Calibrate LLM judges against human labels (`evallab calibrate`)** — Cohen's κ, confusion matrix (TPR/FPR/FNR), Expected Calibration Error (ECE), Rogan–Gladen bias-corrected pass rate, plus position-bias and verbosity-bias diagnostics.
3. **Import directly into downstream apps & CI** — no web server or database required; emits self-contained HTML and Markdown reports and CI exit codes (`0` = SHIP, `1` = HOLD, `2` = error).

## Quickstart

```bash
uv sync --extra dev --extra gemini
uv run pytest

# Run live A/B regression check on the 100-case synthetic Cloud Logging triage suite
uv run evallab run examples/cloud_logging_triage_100.jsonl \
  --limit 10 \
  --model gemini-helium \
  --candidate-model gemini-4-neon \
  --judge gemini-decision-2 \
  --vertexai \
  --out-dir reports/upgrade \
  --html reports/upgrade/gate.html

# Or dry-run offline with deterministic mocks
uv run evallab run examples/cloud_logging_triage_100.jsonl --mock --limit 10 --candidate-model mock-cand

# Run regression gate on existing JSONL trials
uv run evallab gate examples/baseline.jsonl examples/candidate.jsonl --html reports/gate.html

# Run judge calibration diagnostics on synthetic blinded labels
uv run evallab calibrate examples/judge_calibration.jsonl --html reports/calibration.html
```

## Python API

```python
from evallab import EvalRecord, GateConfig, calibrate, gate

report = gate(baseline_records, candidate_records, GateConfig())
print(report.verdict, report.delta_pass_rate, report.ci_low, report.ci_high)
```

## Publishing & Vendor-Comparison Policy

`evallab` is provider-agnostic by design (supports custom judges and Gemini via `google-genai` / `gemini-decision-2`), and any public benchmarks published from this repo evaluate **Gemini models/judges only** (cross-vendor evaluations remain private).
