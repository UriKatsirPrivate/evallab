"""Safe JSONL and YAML loaders for evallab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def load_jsonl(path: Path, model_cls: type[T]) -> list[T]:
    """Load and validate newline-delimited JSON records into Pydantic models."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input file not found: {resolved}")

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


def load_yaml_config(path: Path, model_cls: type[T]) -> T:
    """Safely load a YAML config file using yaml.safe_load."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {resolved}.")
    return model_cls.model_validate(data)
