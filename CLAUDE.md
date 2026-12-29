# evallab — Repository Conventions

Dedicated, delivery-first repo for 2027 Idea #2 (*Why AI evals lie* + `evallab` PyPI/CLI package) and the core Python library imported by Idea #3 (*Model-change check* / `eval.genaitools.cloud`).

Decoupled intentionally from `~/Projects/eval-calibration-lab` (which stays a self-paced personal learning sandbox).

## Engineering & Security Rules
- Pure Python library + CLI (`src/evallab/`); keep core dependencies minimal (`pydantic`, `pyyaml`, `typer`; `google-genai` as optional `[gemini]` extra).
- Every HTML report string must be escaped via `html.escape(..., quote=True)`.
- Load YAML strictly with `yaml.safe_load`. Never use `eval`, `exec`, or shell execution.
- Never log API keys or credentials; use `store=False` for Gemini Interactions API calls.
- Keep statistical calculations deterministic via explicit RNG seeds (`seed=42` default).
- Publishing policy: public benchmarks and demos use Gemini models/judges only (`gemini-4-neon`, `gemini-helium`, `gemini-decision-2`); cross-vendor runs remain private.
- Verify every change with `uv run pytest`.
