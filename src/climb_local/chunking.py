from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from climb_local.jsonl import JsonlZstWriter, iter_jsonl_zst
from climb_local.layout import PipelineLayout
from climb_local.records import grouped_manifest_records, iter_source_records
from climb_local.tokenizer import get_gpt2_encoding
from climb_local.utils import chunk_id_for, write_json


@dataclass(frozen=True)
class ChunkConfig:
    work_dir: Path
    chunk_tokens: int = 512
    overlap_tokens: int = 64
    min_chunk_tokens: int = 128


def chunk_corpus(config: ChunkConfig) -> dict:
    layout = PipelineLayout(config.work_dir).ensure()
    grouped = grouped_manifest_records(layout.records_manifest_path)
    encoding = get_gpt2_encoding()
    stride = config.chunk_tokens - config.overlap_tokens
    if stride <= 0:
        raise ValueError("chunk_tokens must be greater than overlap_tokens")

    summaries: list[dict] = []
    total_chunks = 0
    for source_path_str, records in grouped.items():
        source_path = Path(source_path_str)
        output_path = layout.chunk_dir / f"{source_path.stem}.chunks.jsonl.zst"
        chunk_count = 0
        with JsonlZstWriter(output_path) as writer:
            record_lookup = {row["record_index"]: row for row in records}
            for record_index, raw_obj in iter_source_records(source_path):
                record_meta = record_lookup.get(record_index)
                if record_meta is None:
                    continue
                if raw_obj is None:
                    continue
                text = raw_obj.get("text", "")
                token_ids = encoding.encode(text)
                windows = _windows(
                    n_tokens=len(token_ids),
                    chunk_tokens=config.chunk_tokens,
                    stride=stride,
                    min_chunk_tokens=config.min_chunk_tokens,
                )
                for token_start, token_end in windows:
                    writer.write(
                        {
                            "chunk_id": chunk_id_for(source_path_str, record_index, token_start, token_end),
                            "source_path": source_path_str,
                            "record_index": record_index,
                            "token_start": token_start,
                            "token_end": token_end,
                            "n_tokens": token_end - token_start,
                            "split": record_meta["split"],
                        }
                    )
                    chunk_count += 1
        summaries.append(
            {
                "source_path": source_path_str,
                "chunk_metadata_path": str(output_path),
                "records": len(records),
                "chunks": chunk_count,
            }
        )
        total_chunks += chunk_count

    summary = {
        "chunk_tokens": config.chunk_tokens,
        "overlap_tokens": config.overlap_tokens,
        "min_chunk_tokens": config.min_chunk_tokens,
        "total_chunks": total_chunks,
        "files": summaries,
    }
    write_json(layout.chunk_dir / "summary.json", summary)
    return summary


def _windows(n_tokens: int, chunk_tokens: int, stride: int, min_chunk_tokens: int) -> list[tuple[int, int]]:
    if n_tokens == 0:
        return []
    if n_tokens <= chunk_tokens:
        return [(0, n_tokens)]

    windows: list[tuple[int, int]] = []
    start = 0
    while start < n_tokens:
        end = min(start + chunk_tokens, n_tokens)
        windows.append((start, end))
        if end >= n_tokens:
            break
        start += stride
    if len(windows) > 1:
        windows = [(start, end) for start, end in windows if end - start >= min_chunk_tokens]
    return windows or [(0, n_tokens)]
