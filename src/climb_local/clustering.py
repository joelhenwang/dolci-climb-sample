from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from climb_local.embeddings import iter_chunk_metadata_files, load_embedding_index
from climb_local.jsonl import JsonlZstWriter, iter_jsonl_zst
from climb_local.layout import PipelineLayout
from climb_local.utils import reservoir_sample, write_json


@dataclass(frozen=True)
class ClusterFitConfig:
    work_dir: Path
    clusters: int = 32
    pca_dims: int = 128
    max_samples: int = 2_000_000
    batch_size: int = 4096
    seed: int = 13


@dataclass(frozen=True)
class ClusterAssignConfig:
    work_dir: Path
    batch_size: int = 8192
    device: str = "auto"


def iter_embedding_index_files(embedding_dir: Path) -> list[Path]:
    return sorted(path for path in embedding_dir.glob("*.index.json") if path.is_file())


def fit_clusters(config: ClusterFitConfig) -> dict:
    layout = PipelineLayout(config.work_dir).ensure()
    index_files = iter_embedding_index_files(layout.embedding_dir)
    if not index_files:
        raise FileNotFoundError(f"No embedding index files found in {layout.embedding_dir}")

    train_arrays = []
    input_dim = None
    for index_path in index_files:
        index = load_embedding_index(index_path)
        metadata_rows = list(iter_jsonl_zst(Path(index["metadata_path"])))
        embeddings = np.load(index["embedding_path"], mmap_mode="r")
        mask = np.array([row["split"] == "train" for row in metadata_rows], dtype=bool)
        subset = np.asarray(embeddings[mask], dtype=np.float32)
        if subset.size:
            train_arrays.append(subset)
            input_dim = subset.shape[1]
    if not train_arrays or input_dim is None:
        raise ValueError("No training embeddings were available for clustering.")

    sample = reservoir_sample(train_arrays, max_samples=config.max_samples, seed=config.seed)
    pca_dims = min(config.pca_dims, sample.shape[1], sample.shape[0])
    pca = PCA(n_components=pca_dims, random_state=config.seed)
    reduced = pca.fit_transform(sample)
    kmeans = MiniBatchKMeans(
        n_clusters=config.clusters,
        batch_size=config.batch_size,
        random_state=config.seed,
        n_init="auto",
    )
    kmeans.fit(reduced)

    np.save(layout.centroids_path, kmeans.cluster_centers_)
    joblib.dump(pca, layout.pca_path)
    joblib.dump(kmeans, layout.kmeans_path)

    summary = {
        "clusters": config.clusters,
        "pca_dims": pca_dims,
        "max_samples": config.max_samples,
        "sampled_rows": int(sample.shape[0]),
        "input_dim": int(input_dim),
        "centroids_path": str(layout.centroids_path),
    }
    write_json(layout.cluster_fit_config_path, summary)
    return summary


def assign_clusters(config: ClusterAssignConfig) -> dict:
    layout = PipelineLayout(config.work_dir).ensure()
    centroids = np.load(layout.centroids_path)
    pca = joblib.load(layout.pca_path)
    index_files = iter_embedding_index_files(layout.embedding_dir)
    if not index_files:
        raise FileNotFoundError(f"No embedding index files found in {layout.embedding_dir}")

    counts_by_cluster: dict[int, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0})
    exemplars: dict[int, dict] = {}
    files = []
    use_torch = False
    torch = None
    device = "cpu"
    if config.device != "cpu":
        try:
            import torch as torch_lib

            if config.device == "auto":
                resolved = "cuda" if torch_lib.cuda.is_available() else "cpu"
            else:
                resolved = config.device
            if resolved != "cpu":
                use_torch = True
                torch = torch_lib
                device = resolved
        except ImportError:
            use_torch = False

    for index_path in index_files:
        index = load_embedding_index(index_path)
        metadata_path = Path(index["metadata_path"])
        assignment_path = layout.assignment_dir / f"{metadata_path.name.removesuffix('.jsonl.zst')}.assignments.jsonl.zst"
        metadata_rows = list(iter_jsonl_zst(metadata_path))
        embeddings = np.asarray(np.load(index["embedding_path"], mmap_mode="r"), dtype=np.float32)
        reduced = pca.transform(embeddings)
        if use_torch and torch is not None:
            labels, distances = _assign_torch(reduced, centroids, config.batch_size, torch, device)
        else:
            labels, distances = _assign_numpy(reduced, centroids, config.batch_size)
        with JsonlZstWriter(assignment_path) as writer:
            for row, label, distance in zip(metadata_rows, labels, distances, strict=True):
                label_int = int(label)
                split = row["split"]
                counts_by_cluster[label_int][split] += 1
                exemplar = exemplars.get(label_int)
                if exemplar is None or distance < exemplar["distance"]:
                    exemplars[label_int] = {
                        "chunk_id": row["chunk_id"],
                        "source_path": row["source_path"],
                        "record_index": row["record_index"],
                        "token_start": row["token_start"],
                        "token_end": row["token_end"],
                        "distance": float(distance),
                    }
                writer.write(
                    {
                        **row,
                        "cluster_id": label_int,
                        "distance": float(distance),
                    }
                )
        files.append(
            {
                "metadata_path": str(metadata_path),
                "assignment_path": str(assignment_path),
                "rows": len(metadata_rows),
            }
        )

    natural_frequencies = {}
    total_train = sum(split_counts["train"] for split_counts in counts_by_cluster.values())
    for cluster_id, split_counts in sorted(counts_by_cluster.items()):
        natural_frequencies[str(cluster_id)] = (
            split_counts["train"] / total_train if total_train else 0.0
        )
    summary = {
        "device": device,
        "files": files,
        "cluster_counts": counts_by_cluster,
        "exemplars": exemplars,
        "natural_frequencies": natural_frequencies,
    }
    write_json(layout.cluster_assignment_summary_path, summary)
    return summary


def _assign_numpy(reduced: np.ndarray, centroids: np.ndarray, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    labels = np.empty((reduced.shape[0],), dtype=np.int32)
    distances = np.empty((reduced.shape[0],), dtype=np.float32)
    for start in range(0, reduced.shape[0], batch_size):
        batch = reduced[start : start + batch_size]
        dist = np.sum((batch[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        local_labels = np.argmin(dist, axis=1)
        labels[start : start + batch.shape[0]] = local_labels
        distances[start : start + batch.shape[0]] = dist[np.arange(batch.shape[0]), local_labels]
    return labels, distances


def _assign_torch(
    reduced: np.ndarray,
    centroids: np.ndarray,
    batch_size: int,
    torch,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    centroid_tensor = torch.from_numpy(centroids).to(device=device)
    labels = np.empty((reduced.shape[0],), dtype=np.int32)
    distances = np.empty((reduced.shape[0],), dtype=np.float32)
    for start in range(0, reduced.shape[0], batch_size):
        batch = torch.from_numpy(reduced[start : start + batch_size]).to(device=device)
        dist = torch.cdist(batch, centroid_tensor, p=2) ** 2
        local_distances, local_labels = torch.min(dist, dim=1)
        local_size = batch.shape[0]
        labels[start : start + local_size] = local_labels.cpu().numpy()
        distances[start : start + local_size] = local_distances.cpu().numpy()
    return labels, distances
