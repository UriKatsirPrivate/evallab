"""Internal shared utilities for terminal sanitization, concurrency, fences, and GenAI clients."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import threading
from typing import Any, TypeVar, cast

_T = TypeVar("_T")
_R = TypeVar("_R")
_UNSET = object()

_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ANSI_ESC_RE = re.compile(r"\x1b[@-Z\\-_]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def sanitize_terminal_text(text: str) -> str:
    """Strip ANSI/OSC escape sequences and C0/C1 control chars (preserving \\n and \\t)."""
    cleaned = _ANSI_OSC_RE.sub("", text)
    cleaned = _ANSI_CSI_RE.sub("", cleaned)
    cleaned = _ANSI_ESC_RE.sub("", cleaned)
    return _CONTROL_RE.sub("", cleaned)


def strip_markdown_fences(raw: str) -> str:
    """Remove an outer triple-backtick Markdown code fence if present."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return text


def run_ordered_concurrent(
    items: Sequence[_T],
    worker_fn: Callable[[_T], _R],
    *,
    max_workers: int = 1,
    on_progress: Callable[[int, int, _R], None] | None = None,
) -> list[_R]:
    """Run worker_fn over items sequentially or via ThreadPoolExecutor preserving input order."""
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")

    total = len(items)
    if total == 0:
        return []

    if max_workers == 1 or total == 1:
        results: list[_R] = []
        for idx, item in enumerate(items, start=1):
            res = worker_fn(item)
            results.append(res)
            if on_progress is not None:
                on_progress(idx, total, res)
        return results

    ordered: list[Any] = [_UNSET] * total
    completed = 0
    progress_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=min(max_workers, total)) as pool:
        future_map = {
            pool.submit(worker_fn, item): idx for idx, item in enumerate(items)
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            res = fut.result()
            ordered[idx] = res
            if on_progress is not None:
                with progress_lock:
                    completed += 1
                    on_progress(completed, total, res)

    return cast(list[_R], ordered)


def create_genai_client(
    *,
    vertexai: bool,
    project: str | None,
    location: str,
    api_version: str | None = None,
    caller: str = "evallab",
) -> Any:
    """Lazily instantiate a google.genai.Client for Vertex AI ADC or Gemini Developer API.

    Note: ``api_version`` is applied only when ``vertexai=False`` (Developer API).
    """
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            f"{caller} requires google-genai. Install with: uv sync --extra gemini"
        ) from exc

    if vertexai:
        proj = (project or "").strip() or os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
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
        return genai.Client(vertexai=True, project=proj, location=location)

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY in environment for Gemini Developer API.")
    http_options = {"api_version": api_version} if api_version else None
    if http_options is not None:
        return genai.Client(api_key=api_key, http_options=http_options)
    return genai.Client(api_key=api_key)
