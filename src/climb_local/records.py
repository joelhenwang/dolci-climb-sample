from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from climb_local.jsonl import open_text_zst_reader, close_text_zst_reader, iter_jsonl_zst


def iter_record_manifest(path: Path) -> Iterator[dict]:
    yield from iter_jsonl_zst(path)


def grouped_manifest_records(path: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in iter_record_manifest(path):
        grouped[row["source_path"]].append(row)
    return dict(grouped)


def read_source_record(source_path: Path, record_index: int) -> dict:
    for current_index, row in iter_source_records(source_path):
        if current_index == record_index and row is not None:
            return row
    raise IndexError(f"Record {record_index} not found in {source_path}")


def iter_source_records(source_path: Path) -> Iterator[tuple[int, dict | None]]:
    stream = open_text_zst_reader(source_path)
    try:
        for line_index, line in enumerate(stream):
            if not line.strip():
                yield line_index, None
                continue
            try:
                yield line_index, json.loads(line)
            except json.JSONDecodeError:
                yield line_index, None
    finally:
        close_text_zst_reader(stream)
