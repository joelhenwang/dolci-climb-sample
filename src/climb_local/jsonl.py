from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Iterable, Iterator

import zstandard as zstd


def open_text_zst_reader(path: Path) -> io.TextIOBase:
    raw = path.open("rb")
    reader = zstd.ZstdDecompressor().stream_reader(raw)
    stream = io.TextIOWrapper(reader, encoding="utf-8")
    stream._raw_file = raw  # type: ignore[attr-defined]
    return stream


def close_text_zst_reader(stream: io.TextIOBase) -> None:
    raw = getattr(stream, "_raw_file", None)
    stream.close()
    if raw is not None:
        raw.close()


def iter_jsonl_zst(path: Path) -> Iterator[dict]:
    stream = open_text_zst_reader(path)
    try:
        for line in stream:
            if line.strip():
                yield json.loads(line)
    finally:
        close_text_zst_reader(stream)


class JsonlZstWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._raw = path.open("wb")
        self._writer = zstd.ZstdCompressor(level=3).stream_writer(self._raw)
        self._stream = io.TextIOWrapper(self._writer, encoding="utf-8")

    def write(self, obj: dict) -> None:
        self._stream.write(json.dumps(obj, sort_keys=True))
        self._stream.write("\n")

    def write_many(self, rows: Iterable[dict]) -> None:
        for row in rows:
            self.write(row)

    def close(self) -> None:
        self._stream.flush()
        self._stream.close()
        self._raw.close()

    def __enter__(self) -> "JsonlZstWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
