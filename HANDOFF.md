# Handoff — evallab (2026-12-29)

## Context & Role in 2027 Portfolio

- **Source plan:** `~/Projects/slides-with-claude/ideas-2027/ideas-2027.md` — Idea **#2** (*Why AI evals lie* + `evallab`, Rank #1, Tier 1A).
- **Architectural boundary:** Standalone Python library + CLI (`pip install evallab`), imported directly by **#3** (*Model-change check* / `eval.genaitools.cloud`) and later reused by **#17** and **#23**. Keep it UI-free and server-free (static HTML/Markdown reports only).
- **Decoupled from `~/Projects/eval-calibration-lab`:** `eval-calibration-lab` stays a self-paced personal ML/backend learning repo. This repo (`~/Projects/evallab`) is delivery-first and agent-accelerated.
- **Publishing limit:** Code and adapters stay provider-agnostic; any **public** benchmarks, README tables, or webinar charts evaluate **Gemini models/judges only** (`gemini-4-neon`, `gemini-helium`, `gemini-decision-2`). Cross-vendor comparisons remain private.
- **Time-sensitive window:** Gemini 3.6 & 3.7 Flash retire on Vertex AI on **2027-01-28**. Ship Milestone 1 (`evallab gate` + live runner) first so **#3** can ride that window.

## Current State (`v0.1.0`, commit `d133a0b`)

- **Implemented & tested (`uv run pytest -v` → 15/15 passed):**
  - `schemas.py` — Pydantic v2 contracts (`EvalRecord`, `ToolReceipt`, `GateConfig`, `GateReport`, `CalibrationSample`, `PairwiseFlipSample`, `CalibrationReport`)
  - `invariants.py` — deterministic invariants + code-enforced execution-receipt vetoes (strict conjunction)
  - `gating.py` — group-clustered paired bootstrap CIs, exact two-sided McNemar test, `pass@k` / `pass^k`, cost guard, `SHIP / HOLD` verdict
  - `calibration.py` — Cohen's κ, confusion matrix (TPR/TNR/FPR/FNR), ECE, Rogan–Gladen bias-corrected pass rate, position-bias flip rate, verbosity-bias ratio
  - `judges.py` — `MockJudge` + `GeminiJudge` (`google-genai` Interactions API with `store=False`, Vertex AI support, and `gemini-decision-2` Decisions API on `v1beta`)
  - `report.py`, `io.py`, `cli.py` — XSS-escaped HTML + Markdown reports, `yaml.safe_load`, Typer CLI (`gate`, `calibrate`, `info`, exit codes `0 / 1 / 2`)
  - `examples/` — synthetic baseline/candidate triage JSONL + judge calibration JSONL
- **Git:** Local `main` branch initialized; **no GitHub `origin` remote configured yet**.
- **Environment gotcha:** On this Mac, Santa blocks unverified `.venv/bin/ruff` binaries—verify with `uv run pytest`.

## Suggested Next Steps (New Session in `~/Projects/evallab`)

1. **Pick the ~100-case zero-PII dataset:**
   - Option A: Synthetic Cloud Logging triage traces (from `~/Projects/slides-with-claude/gemini-harness-webinars` Sessions 5–6; exercises `ToolReceipt` vetoes naturally).
   - Option B: Fictional vendor-selection / contract Q&A cases (from `~/Projects/slides-with-claude/past-events/cloud-day-2026/opening/demos/vendor-selection-demo/README.md`).
2. **Milestone 1 (unblocks #3 before Jan 28):**
   - Install live Gemini extra (`uv sync --extra dev --extra gemini`) and verify `GeminiJudge` against Vertex AI (`gemini-helium` / `gemini-4-neon`) and `gemini-decision-2`.
   - Add a live runner (`evallab run`) to execute a baseline vs. candidate model/prompt suite and emit `EvalRecord` JSONL directly into `evallab gate`.
   - Add schema/tool-call breakage diff details to `GateReport` so `#3` can render upgrade reports cleanly.
3. **Milestone 2 (powers *Why AI evals lie* webinar):**
   - Add `evallab label` (fast blinded terminal labeling CLI) + automated A/B vs. B/A position-bias probe runner (`evallab probe-bias`).
   - Hand-label ~100 cases, run intra-Gemini judge calibration (`gemini-4-neon` vs. `gemini-helium` vs. `gemini-decision-2`), and capture real charts for the README and webinar deck.
4. **Add GitHub remote & push** once `UriKatsirPrivate/evallab` is created.
