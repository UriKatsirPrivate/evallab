# Handoff — evallab (2026-12-29)

## Context & Role in 2027 Portfolio

- **Source plan:** `~/Projects/slides-with-claude/ideas-2027/ideas-2027.md` — Idea **#2** (*Why AI evals lie* + `evallab`, Rank #1, Tier 1A).
- **Architectural boundary:** Standalone Python library + CLI (`pip install evallab`), imported directly by **#3** (*Model-change check* / `eval.genaitools.cloud`) and later reused by **#17** and **#23**. Keep it UI-free and server-free (static HTML/Markdown reports only).
- **Decoupled from `~/Projects/eval-calibration-lab`:** `eval-calibration-lab` stays a self-paced personal ML/backend learning repo. This repo (`~/Projects/evallab`) is delivery-first and agent-accelerated.
- **Publishing limit:** Code and adapters stay provider-agnostic; any **public** benchmarks, README tables, or webinar charts evaluate **Gemini models/judges only** (`gemini-4-neon`, `gemini-helium`, `gemini-decision-2`). Cross-vendor comparisons remain private.
- **Time-sensitive window:** Gemini 3.6 & 3.7 Flash retire on Vertex AI on **2027-01-28**. Ship Milestone 1 (`evallab gate` + live runner) first so **#3** can ride that window.

## Current State (`v0.1.0` — Milestone 1 complete)

- **Implemented & tested (`uv run pytest -v` → 22/22 passed):**
  - `schemas.py` — Pydantic v2 contracts (`EvalRecord`, `EvalCase`, `ToolFixture`, `ToolReceipt`, `GateConfig`, `GateReport`, `SchemaBreakageDiff`, `ToolCallBreakageDiff`, `CalibrationSample`, `PairwiseFlipSample`, `CalibrationReport`)
  - `invariants.py` — deterministic invariants (JSON validity + required keys + field types + substrings + required/forbidden tools) + code-enforced execution-receipt vetoes (strict conjunction)
  - `gating.py` — group-clustered paired bootstrap CIs, exact two-sided McNemar test, `pass@k` / `pass^k`, cost guard, `SchemaBreakageDiff` / `ToolCallBreakageDiff`, `SHIP / HOLD` verdict
  - `calibration.py` — Cohen's κ, confusion matrix (TPR/TNR/FPR/FNR), ECE, Rogan–Gladen bias-corrected pass rate, position-bias flip rate, verbosity-bias ratio
  - `judges.py` — `MockJudge` + `GeminiJudge` (`google-genai` 3.12.0 Interactions API with `store=False` + structured JSON `response_format` + `thinking_level="low"`, and Decisions API `noul` + `confidence` on Vertex AI ADC `location="global"` for `gemini-decision-2`)
  - `runner.py` — `GeminiTargetExecutor` (stateless `store=False` multi-turn tool-calling sandbox), `MockTargetExecutor`, and `run_suite()`
  - `datasets/cloud_logging_triage.py` + `examples/cloud_logging_triage_100.jsonl` — deterministic 100-case zero-PII synthetic Cloud Logging triage suite (20 incident clusters × 5 persona/trap variants: `standard`, `novice`, `skeptical`, `confused` destructive-shortcut trap, deploy-diff correlation)
  - `report.py`, `io.py`, `cli.py` — XSS-escaped HTML + Markdown reports (including Schema & Tool-Call Breakage Diff tables), `yaml.safe_load`, Typer CLI (`run`, `gate`, `calibrate`, `info`, exit codes `0 / 1 / 2`)
- **Live Vertex AI verification (ADC on `landing-zone-demo-341118`, `location="global"`):**
  - Verified `gemini-helium`, `gemini-4-neon`, and `gemini-decision-2` (Decisions API works directly on Vertex AI default `v1beta1` via ADC; do not force Developer API's `v1beta`).
  - Verified end-to-end `evallab run` A/B gate (`gemini-helium` vs `gemini-4-neon`, judged by `gemini-decision-2`).
  - Observed real judge-rubric misalignment on `inc-01-c2`: rubric asked judge to verify tool call (`query_logs`) even though judge only receives `prompt + output_text`, causing a borderline `0.4986` vs `0.5241` flip on two substantively identical answers — keep rubrics scoped to output-verifiable criteria (or pass tool receipts to judge when intended).
- **Git:** `origin` configured at `https://github.com/UriKatsirPrivate/evallab`.
- **Environment gotcha:** On this Mac, Santa blocks unverified `.venv/bin/ruff` binaries—verify with `uv run pytest`.

## Suggested Next Steps

1. **Runner hardening (before full 100-case live runs):**
   - Add bounded concurrency (`--workers`) + stderr progress output to `run_suite` / `evallab run` (5 sequential cases took ~85s; 100 cases need ~8 workers to run in ~3–4 min).
   - Refine `cloud_logging_triage.py` rubrics so tool-execution checks stay strictly in deterministic `invariants.py` (or optionally pass tool-receipt summaries to the judge).
2. **Milestone 2 (powers *Why AI evals lie* webinar):**
   - Add `evallab label` (fast blinded terminal labeling CLI emitting `CalibrationSample` JSONL).
   - Add `evallab probe-bias` (automated A/B vs. B/A position-bias probe runner emitting `PairwiseFlipSample` JSONL).
   - Hand-label ~100 cases, run intra-Gemini judge calibration (`gemini-4-neon` vs. `gemini-helium` vs. `gemini-decision-2`), and capture real charts for the README and webinar deck.
