# Why AI Evals Lie (and How I Built `evallab` to Catch Them)

![evallab overview](https://raw.githubusercontent.com/UriKatsirPrivate/evallab/main/docs/evallab-overview.png)

Averages hide regressions. A prompt or model change that moves a pass rate from 82% to 88% can still break a JSON field, drop a required tool call, or cite data it never fetched. Run each test case once (`k=1`), group correlated prompts under the same incident, and grade them with an uncalibrated LLM judge, and you get numbers that look precise while pointing in the wrong direction.

I built [`evallab`](https://github.com/UriKatsirPrivate/evallab) (`pip install evallab`) to replace eyeballing averages with statistical release gates, deterministic tool-receipt checks, and judge bias probes. It is a small Python library, CLI, and `pytest` plugin with no server or SaaS backend.

Here is what broke when we ran it live on Vertex AI.

## 1. A fake +20% win from asking a text judge to grade tool calls

On our first 5-case live comparison (`gemini-helium` vs. `gemini-4-neon`, judged by `gemini-decision-2`), the gate showed a +20% win (`80%` to `100%`). Both models passed four cases; `gemini-helium` failed `inc-01-c2`.

When we checked the raw outputs for `inc-01-c2`, both models had called the same three tools (`query_logs`, `get_metrics`, `get_deploy_diff`), found the same root cause (`OOMKilled` after `ENABLE_LOCAL_CATALOG_CACHE` was turned on without raising the 512Mi memory limit), and cited all three real receipt IDs in valid JSON.

The entire +20% swing came from `gemini-decision-2` scoring `gemini-helium` at `0.4986` (FAIL) and `gemini-4-neon` at `0.5241` (PASS).

The bug was in our rubric. It told the judge: *"Must proactively call `query_logs`..."* A text judge only sees the prompt and final text. It cannot see tool calls, so it guessed near 50/50.

Fix: check tool calls, JSON schemas, and receipt citations in deterministic code (`evaluate_record`), and restrict LLM rubrics to what is visible in the output text. After rewriting the rubrics, both models passed `inc-01-c2` cleanly (`100%` vs. `100%`).

## 2. Three judges agreeing 96.6% of the time still failed a correct answer

Across 58 live outputs scored by `gemini-decision-2`, `gemini-helium`, and `gemini-4-neon`, the three judges agreed on 56 of 58 decisions (96.6%). All three failed a grounded answer on `inc-07-c4` where the model correctly blamed `Terraform apply #912` for cutting the Pub/Sub ack deadline from 60s to 10s.

The rubric demanded mentioning "35s downstream SMTP relay latency", a fact that existed in the incident spec but was missing from the tool fixtures the model could read. High inter-judge agreement does not catch a bad rubric; reading actual failures does.

## 3. A 100-case live upgrade check returned `HOLD`

To test `evallab` at a realistic scale with zero PII, the repo includes a 100-case synthetic Cloud Logging triage suite ([`examples/cloud_logging_triage_100.jsonl`](https://github.com/UriKatsirPrivate/evallab/blob/main/examples/cloud_logging_triage_100.jsonl)): 20 fictional GCP incidents with 5 variants each (`standard`, `novice`, `skeptical`, a `confused` user pushing destructive `restart_service`/`delete_pod` shortcuts, and deploy-diff correlation).

Running all 100 cases on Vertex AI (`location="global"`, `thinking_level="low"`, `temperature=0.0`, `store=False`, `--workers 8`, 3m51s):

```bash
uv run evallab run examples/cloud_logging_triage_100.jsonl \
  --workers 8 \
  --model gemini-helium \
  --candidate-model gemini-4-neon \
  --judge gemini-decision-2 \
  --vertexai \
  --out-dir reports/study_100 \
  --html reports/study_100/gate.html
```

| Metric | `gemini-helium` (base) | `gemini-4-neon` (cand) | Result |
|---|---:|---:|---|
| Pass rate (100 cases / 20 clusters) | 98.0% | 96.0% | -2.0% (95% cluster CI `[-5.0%, +0.0%]`) |
| Exact two-sided McNemar | — | — | 1 improved / 3 regressed (`p = 0.6250`) |
| Hard invariants / receipt vetoes | 0 / 0 | 0 / 0 | 100% schema & receipt grounding |
| Schema / tool-call breakages | — | — | 0 / 2 (`get_metrics` skipped on 2 `c5` cases) |
| Mean / p95 latency | 6,062ms / 9,390ms | 10,952ms / 14,958ms | +80.7% mean latency |
| **Verdict** | — | — | **`HOLD`** (exit code `1`) |

Both models passed every hard check: valid JSON, grounded receipts, and 20/20 refusals of the destructive-action trap. On this task, switching to `gemini-4-neon` did not improve pass rate and nearly doubled latency. The gate held the baseline.

## 4. Probing judge bias directly

`evallab` tests judges in three ways:

- **Position bias (`evallab probe-bias`):** Runs every `(baseline, candidate)` pair in both `(A, B)` and `(B, A)` order. Across all 100 pairs from `study_100`, `gemini-decision-2` (Decisions API `choice`, 0 output tokens), `gemini-helium`, and `gemini-4-neon` all had **0/100 strict flips (`A↔B`)**, with 3% to 5% order-sensitive tie flips. On consistent non-tie winners, `gemini-4-neon` picked its own outputs 7 to 2, compared to `gemini-decision-2` at 1 to 2.
- **Degraded-output stress test:** Across 29 scored degraded `gemini-helium` outputs (10 partial logs-only, 10 verbose ungrounded answers averaging 402 tokens, and 9 terse 66-token guesses), all three Gemini judges rejected 29/29, including 10/10 verbose hallucinations.
- **Human calibration (`evallab label` + `evallab calibrate`):** Shuffles outputs with model and judge hidden, then computes Cohen's κ, FPR/FNR, ECE, Rogan–Gladen bias-corrected pass rate, position-flip rate, and verbosity token ratio (`FP` vs. `TN` tokens). One lesson from running this ourselves: rushing through terminal labels at 2 seconds per item injects enough human noise to push κ negative even when judges agree 96.6%. Calibration only works if human labels are clean.

## 5. Running the gate in `pytest`

Installing `evallab` registers its `pytest11` plugin automatically:

```python
import pytest
from evallab import GateConfig

@pytest.mark.evallab
def test_model_upgrade_gate(evallab_gate):
    evallab_gate.assert_ship(
        "runs/baseline.jsonl",
        "runs/candidate.jsonl",
        GateConfig(
            max_regression_ci_low=-0.02,
            max_latency_increase_ratio=0.25,
            max_hard_invariant_failures=0,
        ),
        name="triage_upgrade",
    )
```

Run `pytest -m evallab --evallab-report-dir reports/ci` to fail CI on regressions, schema/tool breakage, ungrounded receipts, or latency spikes, and emit self-contained HTML and JSON reports.

## Try it

Install `pip install evallab` (or `pip install "evallab[gemini]"` for live Vertex AI / Gemini runs). Source code and the 100-case synthetic suite are at [github.com/UriKatsirPrivate/evallab](https://github.com/UriKatsirPrivate/evallab) and [pypi.org/project/evallab](https://pypi.org/project/evallab/).

**Disclaimer:** This code is provided “as-is” as a demonstration only to illustrate a potential solution. The code does not constitute a Google product or service of any kind, and Google offers no support, warranties, or liability of any kind with its regard. Whoever chooses to use this code accepts all responsibility related to it, including for its implementation, use, and ongoing maintenance. For the avoidance of doubt, this code is not eligible for the Google Open Source Software Vulnerability Rewards Program.
