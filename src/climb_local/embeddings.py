from __future__ import annotations

import math
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from climb_local.jsonl import iter_jsonl_zst
from climb_local.layout import PipelineLayout
from climb_local.records import read_source_record
from climb_local.tokenizer import get_gpt2_encoding
from climb_local.utils import read_json, write_json


def iter_chunk_metadata_files(chunk_dir: Path) -> list[Path]:
    return sorted(path for path in chunk_dir.glob("*.chunks.jsonl.zst") if path.is_file())


@dataclass(frozen=True)
class EmbedConfig:
    work_dir: Path
    backend: str = "sentence-transformers"
    model_name: str = "jinaai/jina-embeddings-v2-base-code"
    batch_size: int = 32
    dtype: str = "float32"
    device: str = "auto"
    hash_dim: int = 256


class EmbeddingBackend:
    def encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class HashEmbeddingBackend(EmbeddingBackend):
    def __init__(self, dim: int) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_index, text in enumerate(texts):
            digest = hashlib.sha1(text.encode("utf-8", errors="ignore")).digest()
            seed = int.from_bytes(digest[:8], "little")
            rng = np.random.default_rng(seed)
            rows[row_index] = rng.standard_normal(self.dim, dtype=np.float32)
        return _normalize(rows)


class SentenceTransformerBackend(EmbeddingBackend):
    def __init__(self, model_name: str, device: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for the default embedding backend. "
                "Install optional dependencies with `pip install -e .[ml]` or use `--backend hash`."
            ) from exc

        actual_device = _resolve_torch_device(device)
        self.model = SentenceTransformer(model_name, device=actual_device, trust_remote_code=True)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=len(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32, copy=False)


class TransformersEmbeddingBackend(EmbeddingBackend):
    def __init__(self, model_name: str, device: str) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers and torch are required for the transformers embedding backend."
            ) from exc
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        actual_device = _resolve_torch_device(device)
        self.device = torch.device(actual_device)
        self.model.to(self.device)
        self.model.eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        tokens = {key: value.to(self.device) for key, value in tokens.items()}
        with self.torch.no_grad():
            output = self.model(**tokens)
        hidden = output.last_hidden_state
        attention_mask = tokens["attention_mask"].unsqueeze(-1)
        masked_hidden = hidden * attention_mask
        pooled = masked_hidden.sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1)
        return _normalize(pooled.detach().cpu().numpy().astype(np.float32))


def embed_chunks(config: EmbedConfig) -> dict:
    layout = PipelineLayout(config.work_dir).ensure()
    metadata_files = iter_chunk_metadata_files(layout.chunk_dir)
    if not metadata_files:
        raise FileNotFoundError(f"No chunk metadata files found under {layout.chunk_dir}")
    backend = build_backend(config)
    summaries: list[dict] = []
    for metadata_path in metadata_files:
        summaries.append(_embed_one_file(layout, config, backend, metadata_path))
    summary = {
        "backend": config.backend,
        "model_name": config.model_name,
        "dtype": config.dtype,
        "files": summaries,
    }
    write_json(layout.embedding_dir / "summary.json", summary)
    return summary


def _embed_one_file(
    layout: PipelineLayout,
    config: EmbedConfig,
    backend: EmbeddingBackend,
    metadata_path: Path,
) -> dict:
    stem = metadata_path.name.removesuffix(".jsonl.zst")
    state_path = layout.state_dir / f"{stem}.embed_state.json"
    output_path = layout.embedding_dir / f"{stem}.npy"
    index_path = layout.embedding_dir / f"{stem}.index.json"
    row_count = sum(1 for _ in iter_jsonl_zst(metadata_path))
    state = read_json(state_path) if state_path.exists() else {}
    rows_completed = int(state.get("rows_completed", 0)) if isinstance(state, dict) else 0
    vector_dim = state.get("vector_dim") if isinstance(state, dict) else None
    dtype = np.float16 if config.dtype == "float16" else np.float32
    memmap = None

    chunk_rows = list(iter_jsonl_zst(metadata_path))
    source_cache: dict[tuple[str, int], list[int]] = {}
    batch_texts: list[str] = []
    batch_indices: list[int] = []

    def flush_batch() -> None:
        nonlocal memmap, rows_completed, vector_dim
        if not batch_texts:
            return
        vectors = backend.encode(batch_texts)
        vectors = _normalize(vectors).astype(dtype, copy=False)
        if vector_dim is None:
            vector_dim = int(vectors.shape[1])
            memmap_shape = (row_count, vector_dim)
            memmap = np.lib.format.open_memmap(output_path, mode="w+", dtype=dtype, shape=memmap_shape)
        elif memmap is None:
            memmap = np.lib.format.open_memmap(
                output_path,
                mode="r+",
                dtype=dtype,
                shape=(row_count, int(vector_dim)),
            )
        for idx, vector in zip(batch_indices, vectors, strict=True):
            memmap[idx] = vector
        rows_completed = max(rows_completed, batch_indices[-1] + 1)
        write_json(
            state_path,
            {
                "metadata_path": str(metadata_path),
                "output_path": str(output_path),
                "rows_completed": rows_completed,
                "row_count": row_count,
                "vector_dim": vector_dim,
            },
        )
        batch_texts.clear()
        batch_indices.clear()

    for row_index, row in enumerate(chunk_rows):
        if row_index < rows_completed:
            continue
        key = (row["source_path"], row["record_index"])
        if key not in source_cache:
            source_row = read_source_record(Path(row["source_path"]), row["record_index"])
            source_cache[key] = get_gpt2_encoding().encode(source_row["text"])
        token_ids = source_cache[key]
        batch_texts.append(get_gpt2_encoding().decode(token_ids[row["token_start"] : row["token_end"]]))
        batch_indices.append(row_index)
        if len(batch_texts) >= config.batch_size:
            flush_batch()
    flush_batch()

    if memmap is None:
        vector_dim = vector_dim or 0
        memmap = np.lib.format.open_memmap(output_path, mode="w+", dtype=dtype, shape=(0, vector_dim))
    memmap.flush()
    write_json(
        index_path,
        {
            "metadata_path": str(metadata_path),
            "embedding_path": str(output_path),
            "dtype": config.dtype,
            "shape": [row_count, int(vector_dim or 0)],
            "backend": config.backend,
            "model_name": config.model_name,
        },
    )
    write_json(
        state_path,
        {
            "metadata_path": str(metadata_path),
            "output_path": str(output_path),
            "rows_completed": row_count,
            "row_count": row_count,
            "vector_dim": int(vector_dim or 0),
            "complete": True,
        },
    )
    return {
        "metadata_path": str(metadata_path),
        "embedding_path": str(output_path),
        "rows": row_count,
        "vector_dim": int(vector_dim or 0),
    }


def build_backend(config: EmbedConfig) -> EmbeddingBackend:
    if config.backend == "hash":
        return HashEmbeddingBackend(config.hash_dim)
    if config.backend == "sentence-transformers":
        return SentenceTransformerBackend(config.model_name, config.device)
    if config.backend == "transformers-auto":
        return TransformersEmbeddingBackend(config.model_name, config.device)
    raise ValueError(f"Unknown embedding backend: {config.backend}")


def load_embedding_index(index_path: Path) -> dict:
    data = read_json(index_path)
    if not isinstance(data, dict):
        raise ValueError(f"Malformed embedding index at {index_path}")
    return data


def load_embedding_memmap(index_path: Path) -> np.memmap:
    data = load_embedding_index(index_path)
    shape = tuple(data["shape"])
    dtype = np.float16 if data["dtype"] == "float16" else np.float32
    return np.load(data["embedding_path"], mmap_mode="r").astype(dtype, copy=False)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return vectors / norms


def _resolve_torch_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
