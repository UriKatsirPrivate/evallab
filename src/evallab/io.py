"""Safe, size-bounded JSONL and non-aliasing YAML loaders for evallab."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
import re
import stat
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


def safe_slug(name: str, *, fallback: str = "report") -> str:
    """Convert an arbitrary identifier into a filesystem-safe filename stem."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return slug or fallback


def safe_child_path(base_dir: Path, filename: str) -> Path:
    """Resolve filename inside base_dir and reject path traversal escapes."""
    root = base_dir.resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Refusing to write outside target directory: {filename}")
    return target


def read_bounded_text(
    path: Path,
    *,
    max_bytes: int = DEFAULT_MAX_YAML_BYTES,
    label: str = "File",
) -> str:
    """Open a regular file and read UTF-8 text while enforcing a strict byte ceiling."""
    resolved = path.resolve()
    try:
        fh = resolved.open("rb")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{label} not found: {resolved}") from exc
    except IsADirectoryError as exc:
        raise FileNotFoundError(f"{label} is a directory, not a file: {resolved}") from exc

    with fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} '{resolved.name}' is not a regular file.")
        if st.st_size > max_bytes:
            raise ValueError(
                f"{label} '{resolved.name}' ({st.st_size} bytes) exceeds size limit ({max_bytes} bytes)."
            )
        raw = fh.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(
                f"{label} '{resolved.name}' exceeds size limit ({max_bytes} bytes)."
            )
    return raw.decode("utf-8")


def load_jsonl(
    path: Path,
    model_cls: type[T],
    *,
    max_bytes: int = DEFAULT_MAX_JSONL_BYTES,
) -> list[T]:
    """Load and validate newline-delimited JSON records into Pydantic models."""
    resolved = path.resolve()
    try:
        fh = resolved.open("rb")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Input file not found: {resolved}") from exc
    except IsADirectoryError as exc:
        raise FileNotFoundError(f"JSONL file is a directory, not a file: {resolved}") from exc

    items: list[T] = []
    bytes_read = 0
    with fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"JSONL file '{resolved.name}' is not a regular file.")
        if st.st_size > max_bytes:
            raise ValueError(
                f"JSONL file '{resolved.name}' ({st.st_size} bytes) exceeds size limit ({max_bytes} bytes)."
            )
        for line_no, raw_bytes in enumerate(fh, start=1):
            bytes_read += len(raw_bytes)
            if bytes_read > max_bytes:
                raise ValueError(
                    f"JSONL file '{resolved.name}' exceeds size limit ({max_bytes} bytes)."
                )
            try:
                line = raw_bytes.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid UTF-8 at {resolved}:{line_no}: {exc}") from exc
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {resolved}:{line_no}: {exc}") from exc
            items.append(model_cls.model_validate(payload))
    return items


def write_jsonl(path: Path, items: Sequence[BaseModel]) -> Path:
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
    content = read_bounded_text(resolved, max_bytes=max_bytes, label="YAML config")
    try:
        raw = yaml.load(content, Loader=_NoAliasSafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {resolved}: {exc}") from exc
    data = {} if raw is None else raw
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {resolved}.")
    return model_cls.model_validate(data)
