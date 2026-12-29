"""Safe, size-bounded JSONL and non-aliasing YAML loaders for evallab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_MAX_JSONL_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_YAML_BYTES = 1 * 1024 * 1024  # 1 MiB


class _NoAliasSafeLoader(yaml.SafeLoader):
    """SafeLoader subclass that rejects YAML aliases to prevent billion-laughs amplification."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise ValueError("YAML anchors/aliases are disallowed for security.")
        return super().compose_node(parent, index)


def _check_file_size(resolved: Path, max_bytes: int, label: str) -> None:
    size = resolved.stat().st_size
    if size > max_bytes:
        raise ValueError(
            f"{label} '{resolved.name}' ({size} bytes) exceeds size limit ({max_bytes} bytes)."
        )


def load_jsonl(
    path: Path,
    model_cls: type[T],
    *,
    max_bytes: int = DEFAULT_MAX_JSONL_BYTES,
) -> list[T]:
    """Load and validate newline-delimited JSON records into Pydantic models."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input file not found: {resolved}")
    _check_file_size(resolved, max_bytes, "JSONL file")

    items: list[T] = []
    with resolved.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {resolved}:{line_no}: {exc}") from exc
            items.append(model_cls.model_validate(payload))
    return items


def write_jsonl(path: Path, items: list[BaseModel]) -> Path:
    """Serialize Pydantic models as newline-delimited JSON."""
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(item.model_dump_json() + "\n")
    return resolved


def load_yaml_config(
    path: Path,
    model_cls: type[T],
    *,
    max_bytes: int = DEFAULT_MAX_YAML_BYTES,
) -> T:
    """Safely load a size-bounded YAML config without alias expansion."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    _check_file_size(resolved, max_bytes, "YAML config")
    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.load(fh, Loader=_NoAliasSafeLoader) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {resolved}.")
    return model_cls.model_validate(data)
