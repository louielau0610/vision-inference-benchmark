"""Deterministic, stdlib-only UTF-8 / LF canonical file serialization utilities."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def normalize_text_newlines(text: str) -> str:
    """Normalize CRLF and bare CR line endings to canonical LF ('\\n')."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_crlf_bytes_to_lf(data: bytes) -> bytes:
    """Convert Windows CRLF sequences to canonical LF bytes without altering any other byte."""
    return data.replace(b"\r\n", b"\n")


def detect_line_endings(data: bytes) -> str:
    """Detect line ending style of raw bytes: 'LF', 'CRLF', 'CR', 'MIXED', or 'NONE'."""
    crlf = data.count(b"\r\n")
    lf_only = data.count(b"\n") - crlf
    cr_only = data.count(b"\r") - crlf
    present = [
        name
        for name, cnt in (("CRLF", crlf), ("LF", lf_only), ("CR", cr_only))
        if cnt > 0
    ]
    if not present:
        return "NONE"
    if len(present) == 1:
        return present[0]
    return "MIXED"


def write_text_canonical(path: Path, text: str, *, atomic: bool = False) -> Path:
    """Write UTF-8 text with explicit LF ('\\n') line endings across all operating systems."""
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_text_newlines(text)
    if atomic:
        tmp = path.with_name(f".{path.name}.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(normalized)
        tmp.replace(path)
    else:
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(normalized)
    return path


def write_bytes_canonical(path: Path, data: bytes, *, atomic: bool = False) -> Path:
    """Write raw bytes cleanly (optionally atomically via sibling temp file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if atomic:
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    else:
        path.write_bytes(data)
    return path


def serialize_json_canonical(
    payload: Any,
    *,
    indent: int = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    trailing_newline: bool = True,
) -> str:
    """Serialize JSON deterministically with LF line separators."""
    text = json.dumps(
        payload,
        indent=indent,
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys,
    )
    text = normalize_text_newlines(text)
    if trailing_newline and not text.endswith("\n"):
        text += "\n"
    return text


def write_json_canonical(
    path: Path,
    payload: Any,
    *,
    indent: int = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    trailing_newline: bool = True,
    atomic: bool = False,
) -> Path:
    """Write deterministic UTF-8 LF JSON across Windows, Linux, and macOS."""
    text = serialize_json_canonical(
        payload,
        indent=indent,
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys,
        trailing_newline=trailing_newline,
    )
    return write_text_canonical(path, text, atomic=atomic)


def write_csv_canonical(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
    *,
    atomic: bool = False,
) -> Path:
    """Write UTF-8 CSV with explicit LF ('\\n') lineterminator across all platforms."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        ordered: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for k in row:
                if k not in seen:
                    seen.add(k)
                    ordered.append(str(k))
        cols = ordered
    else:
        cols = list(fieldnames)

    target = path.with_name(f".{path.name}.tmp") if atomic else path
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=cols,
            extrasaction="ignore",
            lineterminator="\n",
        )
        if cols:
            writer.writeheader()
            for row in rows:
                clean_row = {
                    k: ("" if v is None else v)
                    for k, v in row.items()
                }
                writer.writerow(clean_row)
    if atomic:
        target.replace(path)
    return path
