# evallab

Statistical regression gating, code-enforced execution-receipt vetoes, and LLM-judge calibration for AI systems.

![evallab overview](https://raw.githubusercontent.com/UriKatsirPrivate/evallab/main/docs/evallab-overview.png)

Built as a lightweight, zero-SaaS Python library and CLI (`pip install evallab`) so you can:
1. **Gate prompt/model upgrades statistically (`evallab gate`)** — group-clustered paired bootstrap CIs, exact two-sided McNemar's test, `pass@k` / `pass^k` flakiness, strict-conjunction hard invariants, and execution-receipt vetoes that block ungrounded claims.
2. **Calibrate LLM judges against human labels (`evallab calibrate`)** — Cohen's κ, confusion matrix (TPR/FPR/FNR), Expected Calibration Error (ECE), Rogan–Gladen bias-corrected pass rate, plus position-bias and verbosity-bias diagnostics.
3. **Import directly into downstream apps & CI** — no web server or database required; emits self-contained HTML and Markdown reports and CI exit codes (`0` = SHIP, `1` = HOLD, `2` = error).

## Quickstart

```bash
uv sync --extra dev --extra gemini
uv run pytest

# Run live A/B regression check concurrently on the 100-case synthetic Cloud Logging triage suite
uv run evallab run examples/cloud_logging_triage_100.jsonl \
  --limit 10 --workers 5 \
  --model gemini-helium \
  --candidate-model gemini-4-neon \
  --judge gemini-decision-2 \
  --vertexai \
  --out-dir reports/upgrade \
  --html reports/upgrade/gate.html

# Or dry-run offline with deterministic mocks
uv run evallab run examples/cloud_logging_triage_100.jsonl --mock --limit 10 --workers 4 --candidate-model mock-cand

# Blind-label model outputs in the terminal (resumable, model & judge hidden)
uv run evallab label reports/upgrade/baseline.jsonl reports/upgrade/candidate.jsonl \
  --out labels/human_labels.jsonl

# Probe A/B vs. B/A position bias for a judge
uv run evallab probe-bias reports/upgrade/baseline.jsonl reports/upgrade/candidate.jsonl \
  --judge gemini-decision-2 --workers 5 --out reports/flips_decision2.jsonl

# Score the same human labels across multiple Gemini judges and emit calibration reports
uv run evallab score-judge labels/human_labels.jsonl \
  --judge gemini-decision-2 --workers 5 \
  --flips reports/flips_decision2.jsonl \
  --out reports/cal_decision2.jsonl --calibrate --html reports/cal_decision2.html

# Run regression gate on existing JSONL trials
uv run evallab gate examples/baseline.jsonl examples/candidate.jsonl --html reports/gate.html

# Run judge calibration diagnostics on existing labeled JSONL
uv run evallab calibrate examples/judge_calibration.jsonl --html reports/calibration.html
```

## Python API

```python
from evallab import EvalRecord, GateConfig, calibrate, gate

report = gate(baseline_records, candidate_records, GateConfig())
print(report.verdict, report.delta_pass_rate, report.ci_low, report.ci_high)
```

## Pytest Plugin

Installing `evallab` automatically registers the `pytest11` plugin (`evallab_gate`, `evallab_calibrate`, `evallab_assert_invariants`, `@pytest.mark.evallab`):

```python
import pytest
from evallab import GateConfig

@pytest.mark.evallab
def test_model_upgrade_gate(evallab_gate):
    evallab_gate.assert_ship(
        "runs/baseline.jsonl",
        "runs/candidate.jsonl",
        GateConfig(max_latency_increase_ratio=0.25),
        name="triage_upgrade",
    )
```

Run with optional report export and threshold overrides:

```bash
uv run pytest -m evallab --evallab-report-dir reports/ci --evallab-max-latency-ratio 0.25
```

## Live Intra-Gemini Benchmark (100-Case Synthetic Cloud Logging Triage)

Observed on Vertex AI (`location="global"`, `thinking_level="low"`, `temperature=0.0`, `store=False`, 2026-12-29) over [cloud_logging_triage_100.jsonl](https://github.com/UriKatsirPrivate/evallab/blob/main/examples/cloud_logging_triage_100.jsonl) (100 zero-PII cases across 20 incident clusters):

### Regression Gate (`gemini-helium` → `gemini-4-neon`, judged by `gemini-decision-2`)

| Metric | Baseline (`gemini-helium`) | Candidate (`gemini-4-neon`) | Delta / Verdict |
|---|---:|---:|---|
| Pass rate (20 clusters, 100 cases) | 98.0% | 96.0% | **-2.0%** (95% cluster CI `[-5.0%, +0.0%]`) |
| Exact McNemar (`↑ / ↓`) | — | — | `1↑ / 3↓` (`p=0.6250`) |
| Hard invariant / receipt vetoes | 0 / 0 | 0 / 0 | 100% JSON schema & receipt grounding |
| Schema / tool-call breakages | — | — | `0 / 2` (`get_metrics` omitted on 2 `c5` cases) |
| Mean / p95 latency | 6,062ms / 9,390ms | 10,952ms / 14,958ms | **+80.7%** mean latency |
| **Gate verdict** | — | — | **`HOLD`** (keep baseline) |

### Pairwise Position-Bias Probe (100 A/B vs. B/A Pairs)

| Judge | API Surface | Strict Flips (`A↔B`) | Order-Sensitive Tie Flips | Consistent Winners (`base / cand / tie`) |
|---|---|---:|---:|---|
| `gemini-decision-2` | Decisions API (`choice`, 0 out tok) | `0 / 100` (`0.0%`) | `4 / 100` (`4.0%`) | `2 / 1 / 93` |
| `gemini-helium` | Interactions API (structured JSON) | `0 / 100` (`0.0%`) | `5 / 100` (`5.0%`) | `3 / 5 / 87` |
| `gemini-4-neon` | Interactions API (structured JSON) | `0 / 100` (`0.0%`) | `3 / 100` (`3.0%`) | `2 / 7 / 88` |

## Publishing & Vendor-Comparison Policy

`evallab` is provider-agnostic by design (supports custom judges and Gemini via `google-genai` / `gemini-decision-2`), and any public benchmarks published from this repo evaluate **Gemini models/judges only** (cross-vendor evaluations remain private).
