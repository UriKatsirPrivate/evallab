# Handoff — evallab (2026-12-29)

## Context & Role in 2027 Portfolio

- **Source plan:** `~/Projects/slides-with-claude/ideas-2027/ideas-2027.md` — Idea **#2** (*Why AI evals lie* + `evallab`, Rank #1, Tier 1A).
- **Architectural boundary:** Standalone Python library + CLI (`pip install evallab`), imported directly by **#3** (*Model-change check* / `eval.genaitools.cloud`) and later reused by **#17** and **#23**. Keep it UI-free and server-free (static HTML/Markdown reports only).
- **Decoupled from `~/Projects/eval-calibration-lab`:** `eval-calibration-lab` stays a self-paced personal ML/backend learning repo. This repo (`~/Projects/evallab`) is delivery-first and agent-accelerated.
- **Publishing limit:** Code and adapters stay provider-agnostic; any **public** benchmarks, README tables, or webinar charts evaluate **Gemini models/judges only** (`gemini-4-neon`, `gemini-helium`, `gemini-decision-2`). Cross-vendor comparisons remain private.
- **Time-sensitive window:** Gemini 3.6 & 3.7 Flash retire on Vertex AI on **2027-01-28**. Ship Milestone 1 (`evallab gate` + live runner) first so **#3** can ride that window.

## Current State (`v0.1.0` — Idea #2 engine, pytest plugin & 100-case live run complete)

- **Implemented & tested (`uv run pytest -v` → 33/33 passed):**
  - `schemas.py` — Pydantic v2 contracts (`EvalRecord`, `EvalCase`, `ToolFixture`, `ToolReceipt`, `GateConfig` incl. latency caps, `GateReport` incl. latency mean/p95 & breakage diffs, `SchemaBreakageDiff`, `ToolCallBreakageDiff`, `CalibrationSample`, `PairwiseFlipSample`, `CalibrationReport`)
  - `invariants.py` — deterministic invariants (JSON validity + required keys + field types + substrings + required/forbidden tools) + code-enforced execution-receipt vetoes (strict conjunction)
  - `gating.py` — group-clustered paired bootstrap CIs, exact two-sided McNemar test, `pass@k` / `pass^k`, cost & latency guards (`max_latency_increase_ratio`, `max_p95_latency_ms`), `SchemaBreakageDiff` / `ToolCallBreakageDiff`, `SHIP / HOLD` verdict
  - `calibration.py` — Cohen's κ, confusion matrix (TPR/TNR/FPR/FNR), ECE, Rogan–Gladen bias-corrected pass rate, position-bias flip rate, verbosity-bias ratio
  - `judges.py` — thread-safe `MockJudge` + `GeminiJudge` with transient 429/5xx backoff (`score()` and pairwise `compare()` via Interactions API `store=False` + structured JSON `response_format` + `thinking_level="low"`, and Decisions API `noul` / `choice` on Vertex AI ADC `location="global"` for `gemini-decision-2`)
  - `runner.py` — thread-safe `GeminiTargetExecutor` with transient 429/5xx backoff (stateless `store=False` multi-turn tool-calling sandbox), `MockTargetExecutor`, concurrent `run_suite(max_workers=..., on_progress=...)`
  - `labeling.py` — blinded terminal labeling queue (`build_blinded_queue`, `run_blinded_labeling`, resume-safe append-only JSONL hiding model/judge identities)
  - `probes.py` — concurrent A/B vs. B/A position-bias probe runner (`run_position_bias_probes`) + multi-judge calibration re-scorer (`score_calibration_samples`)
  - `pytest_plugin.py` — auto-discovered `pytest11` plugin (`evallab_gate`, `evallab_calibrate`, `evallab_assert_invariants`, `@pytest.mark.evallab`, `--evallab-report-dir`, threshold CLI overrides, terminal summary)
  - `datasets/cloud_logging_triage.py` + `examples/cloud_logging_triage_100.jsonl` — deterministic 100-case zero-PII synthetic Cloud Logging triage suite with output-scoped rubrics (20 incident clusters × 5 persona/trap variants)
  - `report.py`, `io.py`, `cli.py` — XSS-escaped HTML + Markdown reports (incl. Latency card/column and Schema & Tool-Call Breakage Diff tables), `yaml.safe_load`, Typer CLI (`run`, `gate`, `label`, `probe-bias`, `score-judge`, `calibrate`, `info`)
- **Live 100-case Vertex AI study (ADC on `landing-zone-demo-341118`, `location="global"`, 2026-12-29):**
  - Full 100-case A/B gate (`gemini-helium` → `gemini-4-neon`, judged by `gemini-decision-2`, `--workers 8`, 3m51s): **`HOLD`** (`98.0% → 96.0%`, Δ `-2.0%`, 95% cluster CI `[-5.0%, +0.0%]`, McNemar `1↑/3↓`, `p=0.6250`, 0 invariant/receipt vetoes, 2 optional tool drops, latency `6062ms → 10952ms` / `+80.7%`). Local outputs in `reports/study_100/` (gitignored).
  - 100-pair A/B vs. B/A position-bias probes: `gemini-decision-2` `0%` strict flips (`4%` tie-flips, `2/1/93`), `gemini-helium` `0%` strict flips (`5%` tie-flips, `3/5/87`), `gemini-4-neon` `0%` strict flips (`3%` tie-flips, `2/7/88`).
- **Git:** `origin` configured at `https://github.com/UriKatsirPrivate/evallab`.
- **Environment gotcha:** On this Mac, Santa blocks unverified `.venv/bin/ruff` binaries—verify with `uv run pytest`.

## Suggested Next Steps

1. **Human blind-labeling pass (optional, interactive):**
   - Run `uv run evallab label reports/study_100/baseline.jsonl reports/study_100/candidate.jsonl --limit 100 --out labels/study_100_human.jsonl`, then score all 3 judges (`gemini-decision-2`, `gemini-helium`, `gemini-4-neon`) with `evallab score-judge ... --calibrate --flips ... --html ...` to add human-ground-truth κ / ECE / Rogan–Gladen tables.
2. **Start Idea #3 (`eval.genaitools.cloud` — *Model-change check*):**
   - Import `evallab` directly ahead of the **2027-01-28** Gemini 3.6/3.7 Flash Vertex AI retirement window.
3. **Deferred (waiting by request):**
   - Multi-provider adapters (Claude / vLLM / OpenAI — Gemini-only for now).
   - GitHub Actions CI + PyPI publish (`pip install evallab`).
   - *Why AI Evals Lie* webinar deck & demos.
