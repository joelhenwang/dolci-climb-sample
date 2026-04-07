from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from climb_local.chunking import ChunkConfig, chunk_corpus
from climb_local.clustering import ClusterAssignConfig, ClusterFitConfig, assign_clusters, fit_clusters
from climb_local.corpus import ScanConfig, scan_corpus
from climb_local.embeddings import EmbedConfig, embed_chunks
from climb_local.jsonl import JsonlZstWriter, iter_jsonl_zst
from climb_local.layout import PipelineLayout
from climb_local.materialize import MaterializeConfig, materialize_clusters
from climb_local.search import SearchConfig, search_mixtures


def test_pipeline_end_to_end_with_hash_backend(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    work_dir = tmp_path / "work"
    input_dir.mkdir()
    _write_shard(
        input_dir / "alpha.jsonl.zst",
        [
            {"text": "python code function loop variable bug fix " * 40},
            {"text": "gardening plants compost soil watering tomatoes " * 35},
            {"text": "javascript async await closure api fetch promise " * 38},
        ],
    )
    _write_shard(
        input_dir / "beta.jsonl.zst",
        [
            {"text": "kitchen recipe garlic onion tomato basil pasta " * 34},
            {"text": "rust borrow checker cargo trait lifetime ownership " * 36},
            {"text": "hiking mountain trail boots map weather summit " * 32},
        ],
    )

    inventory = scan_corpus(ScanConfig(input_dir=input_dir, work_dir=work_dir, validation_fraction=0.2, seed=7))
    assert inventory["totals"]["files"] == 2

    chunk_summary = chunk_corpus(ChunkConfig(work_dir=work_dir, chunk_tokens=64, overlap_tokens=8, min_chunk_tokens=16))
    assert chunk_summary["total_chunks"] > 6

    embed_summary = embed_chunks(EmbedConfig(work_dir=work_dir, backend="hash", batch_size=4, hash_dim=32))
    assert len(embed_summary["files"]) == 2

    fit_summary = fit_clusters(ClusterFitConfig(work_dir=work_dir, clusters=2, pca_dims=8, max_samples=512, seed=7))
    assert fit_summary["clusters"] == 2

    assign_summary = assign_clusters(ClusterAssignConfig(work_dir=work_dir, batch_size=16, device="cpu"))
    assert len(assign_summary["files"]) == 2

    materialize_summary = materialize_clusters(MaterializeConfig(work_dir=work_dir))
    assert len(materialize_summary["cluster_manifests"]) == 2

    def fake_train_proxy_gpt2(train_texts, val_texts, config, baseline_val_perplexity=None):
        assert train_texts
        assert val_texts
        mean_len = sum(len(text) for text in train_texts) / len(train_texts)
        val_ppl = 50.0 / max(1.0, mean_len / 50.0)
        if baseline_val_perplexity is not None:
            val_ppl = min(val_ppl, baseline_val_perplexity * 1.01)
        return {
            "train_tokens_consumed": min(config.train_token_budget, 4096),
            "val_loss": float(np.log(val_ppl)),
            "val_perplexity": float(val_ppl),
            "early_stopped": False,
            "device": "cpu",
        }

    monkeypatch.setattr("climb_local.search.train_proxy_gpt2", fake_train_proxy_gpt2)
    search_summary = search_mixtures(
        SearchConfig(
            work_dir=work_dir,
            seed=7,
            random_candidates=8,
            top_k=3,
            local_refinements=4,
            train_token_budget=2048,
            context_length=64,
            batch_size=2,
        )
    )
    assert search_summary["winner"]["name"] == search_summary["results"][0]["name"]
    assert len(search_summary["results"]) == 13


def test_scan_and_chunk_are_deterministic(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    shard_path = input_dir / "data.jsonl.zst"
    _write_shard(
        shard_path,
        [
            {"text": "alpha beta gamma " * 30},
            {"text": "delta epsilon zeta " * 30},
        ],
    )

    first = tmp_path / "first"
    second = tmp_path / "second"
    scan_corpus(ScanConfig(input_dir=input_dir, work_dir=first, validation_fraction=0.25, seed=11))
    chunk_corpus(ChunkConfig(work_dir=first, chunk_tokens=32, overlap_tokens=8, min_chunk_tokens=8))
    scan_corpus(ScanConfig(input_dir=input_dir, work_dir=second, validation_fraction=0.25, seed=11))
    chunk_corpus(ChunkConfig(work_dir=second, chunk_tokens=32, overlap_tokens=8, min_chunk_tokens=8))

    first_layout = PipelineLayout(first).ensure()
    second_layout = PipelineLayout(second).ensure()
    assert _read_all(first_layout.records_manifest_path) == _read_all(second_layout.records_manifest_path)

    first_chunks = sorted(first_layout.chunk_dir.glob("*.chunks.jsonl.zst"))[0]
    second_chunks = sorted(second_layout.chunk_dir.glob("*.chunks.jsonl.zst"))[0]
    assert _read_all(first_chunks) == _read_all(second_chunks)


def test_embed_resume_is_idempotent(tmp_path):
    input_dir = tmp_path / "input"
    work_dir = tmp_path / "work"
    input_dir.mkdir()
    _write_shard(
        input_dir / "resume.jsonl.zst",
        [
            {"text": "resume embedding state one " * 25},
            {"text": "resume embedding state two " * 25},
        ],
    )
    scan_corpus(ScanConfig(input_dir=input_dir, work_dir=work_dir, validation_fraction=0.5, seed=5))
    chunk_corpus(ChunkConfig(work_dir=work_dir, chunk_tokens=32, overlap_tokens=8, min_chunk_tokens=8))
    embed_chunks(EmbedConfig(work_dir=work_dir, backend="hash", batch_size=1, hash_dim=16))

    layout = PipelineLayout(work_dir).ensure()
    index_path = sorted(layout.embedding_dir.glob("*.index.json"))[0]
    embedding_path = Path(json.loads(index_path.read_text())["embedding_path"])
    original = np.load(embedding_path)

    state_path = sorted(layout.state_dir.glob("*.embed_state.json"))[0]
    state = json.loads(state_path.read_text())
    state["rows_completed"] = max(0, state["rows_completed"] - 1)
    state.pop("complete", None)
    state_path.write_text(json.dumps(state), encoding="utf-8")

    embed_chunks(EmbedConfig(work_dir=work_dir, backend="hash", batch_size=1, hash_dim=16))
    rerun = np.load(embedding_path)
    np.testing.assert_allclose(original, rerun)


def _write_shard(path: Path, rows: list[dict]) -> None:
    with JsonlZstWriter(path) as writer:
        writer.write_many(rows)


def _read_all(path: Path) -> list[dict]:
    return list(iter_jsonl_zst(path))
