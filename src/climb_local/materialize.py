from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from climb_local.jsonl import JsonlZstWriter, iter_jsonl_zst
from climb_local.layout import PipelineLayout
from climb_local.records import read_source_record
from climb_local.tokenizer import get_gpt2_encoding
from climb_local.utils import read_json, write_json


@dataclass(frozen=True)
class MaterializeConfig:
    work_dir: Path


def materialize_clusters(config: MaterializeConfig) -> dict:
    layout = PipelineLayout(config.work_dir).ensure()
    assignment_files = sorted(layout.assignment_dir.glob("*.assignments.jsonl.zst"))
    if not assignment_files:
        raise FileNotFoundError(f"No assignment files found in {layout.assignment_dir}")

    encoding = get_gpt2_encoding()
    cluster_rows: dict[int, list[dict]] = defaultdict(list)
    materialized_files = []

    for assignment_path in assignment_files:
        rows = list(iter_jsonl_zst(assignment_path))
        if not rows:
            continue
        source_path = Path(rows[0]["source_path"])
        materialized_path = layout.materialized_dir / f"{source_path.stem}.materialized.jsonl.zst"
        with JsonlZstWriter(materialized_path) as writer:
            for row_index, row in enumerate(rows):
                source_obj = read_source_record(Path(row["source_path"]), row["record_index"])
                token_ids = encoding.encode(source_obj["text"])
                chunk_text = encoding.decode(token_ids[row["token_start"] : row["token_end"]])
                materialized = {
                    "text": chunk_text,
                    "chunk_id": row["chunk_id"],
                    "cluster_id": row["cluster_id"],
                    "source_path": row["source_path"],
                    "record_index": row["record_index"],
                    "token_start": row["token_start"],
                    "token_end": row["token_end"],
                    "n_tokens": row["n_tokens"],
                    "split": row["split"],
                    "distance": row["distance"],
                }
                writer.write(materialized)
                cluster_rows[int(row["cluster_id"])].append(materialized)
        materialized_files.append({"source_path": str(source_path), "materialized_path": str(materialized_path)})

    cluster_manifest_files = []
    natural_frequencies = {}
    total_train = 0
    train_counts = {}
    for cluster_id, rows in sorted(cluster_rows.items()):
        cluster_path = layout.cluster_manifest_dir / f"cluster-{cluster_id:03d}.jsonl.zst"
        with JsonlZstWriter(cluster_path) as writer:
            writer.write_many(rows)
        train_count = sum(1 for row in rows if row["split"] == "train")
        train_counts[cluster_id] = train_count
        total_train += train_count
        cluster_manifest_files.append({"cluster_id": cluster_id, "manifest_path": str(cluster_path), "rows": len(rows)})

    for cluster_id, train_count in sorted(train_counts.items()):
        natural_frequencies[str(cluster_id)] = train_count / total_train if total_train else 0.0

    baseline_payload = {
        "name": "baseline",
        "weights": natural_frequencies,
        "total_train_rows": total_train,
    }
    write_json(layout.baseline_mixture_path, baseline_payload)

    summary = {
        "materialized_files": materialized_files,
        "cluster_manifests": cluster_manifest_files,
        "baseline_mixture_path": str(layout.baseline_mixture_path),
    }
    write_json(layout.materialized_dir / "summary.json", summary)
    return summary
