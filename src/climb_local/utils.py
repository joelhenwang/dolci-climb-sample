from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Iterable, Iterator, Sequence, TypeVar

import numpy as np

T = TypeVar("T")


def stable_hash(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:16], 16)


def deterministic_score(*parts: object, seed: int) -> float:
    joined = "::".join(str(part) for part in parts)
    value = stable_hash(f"{seed}::{joined}")
    return value / float(16**16 - 1)


def chunk_id_for(source_path: str, record_index: int, token_start: int, token_end: int) -> str:
    digest = hashlib.sha1(
        f"{source_path}:{record_index}:{token_start}:{token_end}".encode("utf-8")
    ).hexdigest()
    return digest[:20]


def ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: object) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def batched(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def reservoir_sample(
    arrays: Iterable[np.ndarray],
    max_samples: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sample: np.ndarray | None = None
    filled = 0
    seen = 0
    for array in arrays:
        if array.size == 0:
            continue
        if sample is None:
            sample = np.empty((max_samples, array.shape[1]), dtype=array.dtype)
        for row in array:
            seen += 1
            if filled < max_samples:
                sample[filled] = row
                filled += 1
                continue
            idx = int(rng.integers(0, seen))
            if idx < max_samples:
                sample[idx] = row
    if sample is None:
        raise ValueError("No vectors were available for sampling.")
    return sample[:filled]
