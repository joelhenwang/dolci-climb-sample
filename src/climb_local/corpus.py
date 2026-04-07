from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from climb_local.jsonl import JsonlZstWriter, open_text_zst_reader, close_text_zst_reader
from climb_local.layout import PipelineLayout
from climb_local.tokenizer import get_gpt2_encoding
from climb_local.utils import deterministic_score, write_json


@dataclass(frozen=True)
class ScanConfig:
    input_dir: Path
    work_dir: Path
    validation_fraction: float = 0.002
    seed: int = 13
    sample_chars: int = 256


def discover_corpus_files(input_dir: Path) -> list[Path]:
    return sorted(path.resolve() for path in input_dir.rglob("*.jsonl.zst"))


def scan_corpus(config: ScanConfig) -> dict:
    layout = PipelineLayout(config.work_dir).ensure()
    encoding = get_gpt2_encoding()
    files = discover_corpus_files(config.input_dir)
    if not files:
        raise FileNotFoundError(f"No .jsonl.zst files found under {config.input_dir}")

    inventory_files: list[dict] = []
    totals = {
        "files": 0,
        "records": 0,
        "kept_records": 0,
        "skipped_records": 0,
        "malformed_records": 0,
        "bytes": 0,
        "tokens": 0,
        "validation_tokens": 0,
    }

    with JsonlZstWriter(layout.records_manifest_path) as manifest_writer:
        for shard_path in files:
            shard_summary = _scan_one_shard(
                shard_path=shard_path,
                manifest_writer=manifest_writer,
                encoding=encoding,
                validation_fraction=config.validation_fraction,
                seed=config.seed,
            )
            inventory_files.append(shard_summary)
            totals["files"] += 1
            totals["records"] += shard_summary["records"]
            totals["kept_records"] += shard_summary["kept_records"]
            totals["skipped_records"] += shard_summary["skipped_records"]
            totals["malformed_records"] += shard_summary["malformed_records"]
            totals["bytes"] += shard_summary["bytes"]
            totals["tokens"] += shard_summary["tokens"]
            totals["validation_tokens"] += shard_summary["validation_tokens"]

    inventory = {
        "config": {
            "input_dir": str(config.input_dir.resolve()),
            "work_dir": str(config.work_dir.resolve()),
            "validation_fraction": config.validation_fraction,
            "seed": config.seed,
            "tokenizer": "gpt2",
        },
        "totals": totals,
        "files": inventory_files,
    }
    write_json(layout.inventory_path, inventory)
    return inventory


def _scan_one_shard(
    shard_path: Path,
    manifest_writer: JsonlZstWriter,
    encoding,
    validation_fraction: float,
    seed: int,
) -> dict:
    rows: list[dict] = []
    records = 0
    kept_records = 0
    skipped_records = 0
    malformed_records = 0
    tokens = 0

    for line_index, raw_obj in enumerate(_iter_safe_json(shard_path)):
        records += 1
        if raw_obj is None:
            malformed_records += 1
            continue
        text = raw_obj.get("text")
        if not isinstance(text, str) or not text.strip():
            skipped_records += 1
            continue
        token_ids = encoding.encode(text)
        n_tokens = len(token_ids)
        if n_tokens == 0:
            skipped_records += 1
            continue
        rows.append(
            {
                "source_path": str(shard_path),
                "record_index": line_index,
                "n_tokens": n_tokens,
                "score": deterministic_score(shard_path, line_index, seed=seed),
            }
        )
        kept_records += 1
        tokens += n_tokens

    target_val_tokens = int(round(tokens * validation_fraction))
    rows.sort(key=lambda row: row["score"])
    selected: set[int] = set()
    selected_tokens = 0
    for row in rows:
        if selected_tokens >= target_val_tokens:
            break
        selected.add(row["record_index"])
        selected_tokens += row["n_tokens"]
    rows.sort(key=lambda row: row["record_index"])
    for row in rows:
        manifest_writer.write(
            {
                "source_path": row["source_path"],
                "record_index": row["record_index"],
                "n_tokens": row["n_tokens"],
                "split": "val" if row["record_index"] in selected else "train",
            }
        )

    return {
        "path": str(shard_path),
        "bytes": shard_path.stat().st_size,
        "records": records,
        "kept_records": kept_records,
        "skipped_records": skipped_records,
        "malformed_records": malformed_records,
        "tokens": tokens,
        "validation_tokens": selected_tokens,
    }


def _iter_safe_json(path: Path) -> Iterator[dict | None]:
    import json

    stream = open_text_zst_reader(path)
    try:
        for line in stream:
            if not line.strip():
                yield None
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield None
    finally:
        close_text_zst_reader(stream)
