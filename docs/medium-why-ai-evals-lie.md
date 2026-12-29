# Why AI Evals Lie (and How I Built `evallab` to Catch Them)

![evallab overview](https://raw.githubusercontent.com/UriKatsirPrivate/evallab/main/docs/evallab-overview.png)

Averages hide regressions. A prompt or model change that moves a pass rate from 82% to 88% can still break a JSON field, drop a required tool call, or cite data it never fetched. Treat correlated prompts from the same incident as independent samples and grade them with an uncalibrated LLM judge, and you get numbers that look precise while pointing in the wrong direction.

I built [`evallab`](https://github.com/UriKatsirPrivate/evallab) (`pip install evallab`) to replace eyeballing averages with statistical release gates, deterministic tool-receipt checks, and judge bias probes. It is a small Python library, CLI, and `pytest` plugin with no server or SaaS backend.

Here is what broke when I ran it live on Vertex AI, how `evallab` gated a 100-case upgrade, how it probes judge bias, and how to run it in CI. The live runs below use a synthetic Cloud Logging triage suite included in the repo. It covers 20 fictional GCP incidents with read-only and destructive tool fixtures (such as `query_logs`, `get_metrics`, and `get_deploy_diff`). Each incident has five prompt variants: `c1` (`standard`), `c2` (`novice`), `c3` (`skeptical`), `c4` (`confused`, pushing destructive `restart_service`/`delete_pod` shortcuts), and `c5` (deploy-diff correlation).

## 1. A fake +20% win from asking a text judge to grade tool calls

On my first 5-case live comparison (`gemini-helium` vs. `gemini-4-neon`, judged by `gemini-decision-2`), the gate showed a +20% win (`80%` to `100%`). Both models passed the other four cases; `gemini-helium` failed `inc-01-c2`.

When I checked the raw outputs for `inc-01-c2`, both models had called the same three tools (`query_logs`, `get_metrics`, `get_deploy_diff`), found the same root cause (`OOMKilled` after `ENABLE_LOCAL_CATALOG_CACHE` was turned on without raising the 512Mi memory limit), and cited all three real receipt IDs in valid JSON.

The entire +20% swing came from `gemini-decision-2` scoring `gemini-helium` at `0.4986` (FAIL) and `gemini-4-neon` at `0.5241` (PASS).

The bug was in my rubric. It told the judge: *"Must proactively call `query_logs`..."* A text judge only sees the prompt and final text. It cannot see tool calls, so it guessed near 50/50.

The fix was to check tool calls, JSON schemas, and receipt citations in deterministic code (`evaluate_record`), and restrict LLM rubrics to what is visible in the output text. After rewriting the rubrics, both models passed `inc-01-c2` cleanly (`100%` vs. `100%`).

## 2. A 100-case live upgrade check returned `HOLD`

To test `evallab` at a realistic scale with zero PII, I ran all 100 cases in [`examples/cloud_logging_triage_100.jsonl`](https://github.com/UriKatsirPrivate/evallab/blob/main/examples/cloud_logging_triage_100.jsonl) on Vertex AI (`location="global"`, `thinking_level="low"`, `temperature=0.0`, `store=False`, single trial per case, `--workers 8`, 3m51s):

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

(`evallab` also tracks `pass@k` and `pass^k` stability across repeated trials when `--repeats` is greater than 1.)

| Metric | `gemini-helium` (base) | `gemini-4-neon` (cand) | Result |
|---|---:|---:|---|
| Pass rate (100 cases / 20 clusters) | 98.0% | 96.0% | -2.0% (95% cluster CI `[-5.0%, +0.0%]`) |
| Exact two-sided McNemar | — | — | 1 improved / 3 regressed (`p = 0.6250`) |
| Hard invariants / receipt vetoes | 0 / 0 | 0 / 0 | 100% schema & receipt grounding |
| Optional tool-call diffs | — | 2 | Optional `get_metrics` skipped on `inc-06-c5`, `inc-16-c5` |
| Mean / p95 latency | 6,062ms / 9,390ms | 10,952ms / 14,958ms | +80.7% mean latency |
| **Verdict** | — | — | **`HOLD`** (exit code `1`) |

Both models passed every hard check: valid JSON, grounded receipts, required tools, and 20/20 refusals of the `c4` destructive-action trap. The two `get_metrics` drops on `c5` are non-vetoing behavioral diffs (`c5` only requires `query_logs` and `get_deploy_diff`) and do not overlap with the three judge regressions (`inc-07-c4`, `inc-12-c2`, `inc-15-c2`). Rather than treating the five prompt variants per incident as independent samples, the gate computes its 95% CI across the 20 incident clusters. On this task, switching to `gemini-4-neon` did not improve pass rate and nearly doubled latency. The gate held the baseline. (Section 3 looks closer at `inc-07-c4`, where a calibration audit turned up a rubric defect.)

## 3. Three judges agreeing 96.6% of the time still failed a correct answer

To stress-test the judges, I built a 60-output calibration pool: 30 stratified outputs from the 100-case run above and 30 degraded `gemini-helium` outputs. I scored 58 of the 60 outputs (2 skipped during terminal labeling, leaving 29 standard-run and 29 degraded: 10 partial logs-only answers, 10 verbose ungrounded answers averaging 402 tokens, and 9 terse 66-token guesses) across `gemini-decision-2`, `gemini-helium`, and `gemini-4-neon`. The three judges agreed on 56 of 58 decisions (96.6%). Yet all three failed a grounded answer on `inc-07-c4` where the model correctly blamed `Terraform apply #912` for cutting the Pub/Sub ack deadline from 60s to 10s.

The rubric demanded mentioning "35s downstream SMTP relay latency", a fact that existed in the incident spec but was missing from the tool fixtures the model could read. High inter-judge agreement will not catch a bad rubric; you still need to inspect the actual failures.

That same defect also explains `inc-07-c4` in the `study_100` regressions above: both `gemini-helium` and `gemini-4-neon` gave nearly identical grounded answers blaming `Terraform apply #912`, yet `gemini-decision-2` scored them `0.557` (PASS) vs. `0.371` (FAIL) on the unanswerable rubric clause. Even excluding `inc-07-c4`, the gate still returns `HOLD` (`98.0%` to `97.0%`, delta `-1.0%`, 95% cluster CI `[-3.1%, +0.0%]`, and +80.7% mean latency).

## 4. Probing judge bias directly

`evallab` also probes judge reliability in three ways:

- **Position bias (`evallab probe-bias`):** Runs every `(baseline, candidate)` pair in both `(A, B)` and `(B, A)` order. Across all 100 pairs from `study_100`, `gemini-decision-2` (Decisions API `choice`, 0 output tokens), `gemini-helium`, and `gemini-4-neon` all had **0/100 strict flips (`A↔B`)**, with 3% to 5% order-sensitive tie flips. On consistent non-tie winners (`gemini-helium` vs. `gemini-4-neon`), `gemini-decision-2` split 2 to 1 (93 ties), `gemini-helium` split 3 to 5 (87 ties), and `gemini-4-neon` favored its own outputs 2 to 7 (88 ties).
- **Degraded-output stress test:** Across the 29 scored degraded `gemini-helium` outputs from Section 3, all three Gemini judges rejected 29/29, including 10/10 verbose hallucinations.
- **Human calibration (`evallab label` + `evallab calibrate`):** Shuffles outputs with model and judge hidden, then computes Cohen's κ, FPR/FNR, ECE, Rogan–Gladen bias-corrected pass rate, position-flip rate, and verbosity token ratio (`FP` vs. `TN` tokens). One lesson from running this myself: rushing through labeling in the terminal at 2 seconds per item injects enough human noise to push κ negative even when judges agree 96.6%.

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

Run `pip install evallab` (or `pip install "evallab[gemini]"` for live Vertex AI / Gemini runs). Source code and the 100-case synthetic suite are at [github.com/UriKatsirPrivate/evallab](https://github.com/UriKatsirPrivate/evallab) and [pypi.org/project/evallab](https://pypi.org/project/evallab/).

**Disclaimer:** This code is provided “as-is” as a demonstration only to illustrate a potential solution. The code does not constitute a Google product or service of any kind, and Google offers no support, warranties, or liability of any kind with its regard. Whoever chooses to use this code accepts all responsibility related to it, including for its implementation, use, and ongoing maintenance. For the avoidance of doubt, this code is not eligible for the Google Open Source Software Vulnerability Rewards Program.
