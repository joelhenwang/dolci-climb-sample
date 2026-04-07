from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineLayout:
    work_dir: Path

    def ensure(self) -> "PipelineLayout":
        for path in [
            self.work_dir,
            self.scan_dir,
            self.chunk_dir,
            self.embedding_dir,
            self.clustering_dir,
            self.assignment_dir,
            self.manifest_dir,
            self.materialized_dir,
            self.search_dir,
            self.state_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)
        self.cluster_manifest_dir.mkdir(parents=True, exist_ok=True)
        self.mixture_manifest_dir.mkdir(parents=True, exist_ok=True)
        return self

    @property
    def scan_dir(self) -> Path:
        return self.work_dir / "scan"

    @property
    def chunk_dir(self) -> Path:
        return self.work_dir / "chunks"

    @property
    def embedding_dir(self) -> Path:
        return self.work_dir / "embeddings"

    @property
    def clustering_dir(self) -> Path:
        return self.work_dir / "clustering"

    @property
    def assignment_dir(self) -> Path:
        return self.work_dir / "assignments"

    @property
    def manifest_dir(self) -> Path:
        return self.work_dir / "manifests"

    @property
    def cluster_manifest_dir(self) -> Path:
        return self.manifest_dir / "clusters"

    @property
    def mixture_manifest_dir(self) -> Path:
        return self.manifest_dir / "mixtures"

    @property
    def materialized_dir(self) -> Path:
        return self.work_dir / "materialized"

    @property
    def search_dir(self) -> Path:
        return self.work_dir / "search"

    @property
    def state_dir(self) -> Path:
        return self.work_dir / "state"

    @property
    def inventory_path(self) -> Path:
        return self.scan_dir / "inventory.json"

    @property
    def records_manifest_path(self) -> Path:
        return self.scan_dir / "records.jsonl.zst"

    @property
    def cluster_fit_config_path(self) -> Path:
        return self.clustering_dir / "cluster_fit_config.json"

    @property
    def centroids_path(self) -> Path:
        return self.clustering_dir / "centroids.npy"

    @property
    def pca_path(self) -> Path:
        return self.clustering_dir / "pca.joblib"

    @property
    def kmeans_path(self) -> Path:
        return self.clustering_dir / "kmeans.joblib"

    @property
    def cluster_assignment_summary_path(self) -> Path:
        return self.assignment_dir / "summary.json"

    @property
    def baseline_mixture_path(self) -> Path:
        return self.mixture_manifest_dir / "baseline.json"

    @property
    def search_summary_path(self) -> Path:
        return self.search_dir / "search_summary.json"
