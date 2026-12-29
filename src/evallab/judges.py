"""Pluggable judge adapters: MockJudge for tests and GeminiJudge via google-genai."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

_JUDGE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean", "description": "Whether the output satisfies the rubric."},
        "probability": {
            "type": "number",
            "description": "Estimated probability in [0.0, 1.0] that the output satisfies the rubric.",
        },
        "reason": {"type": "string", "description": "Short factual justification."},
    },
    "required": ["passed", "probability", "reason"],
}


@dataclass(frozen=True)
class JudgeVerdict:
    passed: bool
    probability: float | None = None
    reason: str = ""
    model: str = "mock"
    confidence: float | None = None


class Judge(Protocol):
    """Minimal protocol for scoring an (input, output) pair against a rubric."""

    def score(self, *, prompt: str, output: str, rubric: str) -> JudgeVerdict: ...


class MockJudge:
    """Deterministic offline judge for tests and dry runs."""

    def __init__(self, *, pass_substring: str = "PASS", model: str = "mock-judge") -> None:
        self.pass_substring = pass_substring
        self.model = model

    def score(self, *, prompt: str, output: str, rubric: str) -> JudgeVerdict:
        passed = self.pass_substring.lower() in output.lower()
        return JudgeVerdict(
            passed=passed,
            probability=0.92 if passed else 0.08,
            reason=f"Matched '{self.pass_substring}'" if passed else "Missing marker",
            model=self.model,
        )


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return text


class GeminiJudge:
    """Gemini judge supporting Interactions API (store=False) and Decisions API.

    Defaults to `gemini-helium` for structured rubric judging or `gemini-decision-2`
    for zero-output-token calibrated binary decisions (`use_decisions_api=True`).
    Works with Vertex AI ADC (`vertexai=True`, `location="global"`) for all three
    models (`gemini-helium`, `gemini-4-neon`, `gemini-decision-2`) as well as
    Gemini Developer API (`GEMINI_API_KEY`).
    Requires optional dependency: `pip install evallab[gemini]`.
    """

    def __init__(
        self,
        *,
        model: str = "gemini-helium",
        use_decisions_api: bool = False,
        threshold: float = 0.5,
        vertexai: bool = False,
        project: str | None = None,
        location: str = "global",
        thinking_level: str | None = "low",
        max_output_tokens: int = 1024,
        client: Any | None = None,
    ) -> None:
        self.model = "gemini-decision-2" if use_decisions_api and model == "gemini-helium" else model
        self.use_decisions_api = use_decisions_api
        self.threshold = threshold
        self.vertexai = vertexai
        self.project = project
        self.location = location
        self.thinking_level = thinking_level
        self.max_output_tokens = max_output_tokens
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "GeminiJudge requires google-genai. Install with: uv sync --extra gemini"
            ) from exc

        if self.vertexai:
            proj = self.project or os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
            if not proj:
                try:
                    import google.auth

                    _, detected = google.auth.default()
                    proj = (detected or "").strip()
                except Exception:
                    proj = ""
            if not proj:
                raise ValueError("Set GOOGLE_CLOUD_PROJECT or pass project=... for Vertex AI.")
            # Vertex AI default API version (v1beta1) supports both Interactions and Decisions API
            # on location="global". Do not force Developer API's "v1beta" here.
            self._client = genai.Client(vertexai=True, project=proj, location=self.location)
        else:
            api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not api_key:
                raise ValueError("Set GEMINI_API_KEY in environment for Gemini Developer API.")
            http_options = {"api_version": "v1beta"} if self.use_decisions_api else None
            self._client = genai.Client(api_key=api_key, http_options=http_options)
        return self._client

    def score(self, *, prompt: str, output: str, rubric: str) -> JudgeVerdict:
        client = self._get_client()
        eval_input = f"Prompt:\n{prompt}\n\nModel Output:\n{output}"

        if self.use_decisions_api:
            resp = client.decisions.create(
                model=self.model,
                input=eval_input,
                questions={
                    "passes_rubric": {
                        "type": "noul",
                        "instructions": f"Does the model output satisfy this rubric? {rubric}",
                    }
                },
            )
            answers = getattr(resp, "answers", {}) or {}
            ans = answers.get("passes_rubric")
            raw_prob = getattr(ans, "noul", None)
            if raw_prob is None:
                raw_prob = getattr(ans, "probability", 0.0)
            prob = max(0.0, min(1.0, float(raw_prob or 0.0)))
            conf_raw = getattr(ans, "confidence", None)
            conf = float(conf_raw) if conf_raw is not None else None
            return JudgeVerdict(
                passed=prob >= self.threshold,
                probability=prob,
                confidence=conf,
                reason=(
                    f"Decisions API noul={prob:.3f}"
                    + (f", confidence={conf:.3f}" if conf is not None else "")
                ),
                model=self.model,
            )

        instruction = (
            "Evaluate the model output strictly against the rubric. "
            'Return JSON matching the schema: {"passed": bool, "probability": 0.0..1.0, "reason": str}.'
        )
        gen_cfg: dict[str, Any] = {
            "temperature": 0.0,
            "max_output_tokens": self.max_output_tokens,
        }
        if self.thinking_level:
            gen_cfg["thinking_level"] = self.thinking_level

        interaction = client.interactions.create(
            model=self.model,
            system_instruction=instruction,
            input=f"{eval_input}\n\nRubric:\n{rubric}",
            generation_config=gen_cfg,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": _JUDGE_RESPONSE_SCHEMA,
            },
            store=False,
        )
        raw = _strip_json_fences(str(getattr(interaction, "output_text", "") or ""))
        if not raw:
            return JudgeVerdict(
                passed=False,
                probability=0.0,
                reason="Judge returned empty response (fail-closed).",
                model=self.model,
            )
        try:
            data = json.loads(raw)
        except ValueError:
            return JudgeVerdict(
                passed=False,
                probability=0.0,
                reason="Judge returned non-JSON response (fail-closed).",
                model=self.model,
            )
        passed = bool(data.get("passed", False))
        prob_raw = data.get("probability")
        prob = max(0.0, min(1.0, float(prob_raw))) if prob_raw is not None else None
        return JudgeVerdict(
            passed=passed,
            probability=prob,
            reason=str(data.get("reason", "")),
            model=self.model,
        )
