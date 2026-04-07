from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from climb_local.jsonl import JsonlZstWriter, iter_jsonl_zst
from climb_local.layout import PipelineLayout
from climb_local.proxy_lm import ProxyTrainConfig, train_proxy_gpt2
from climb_local.utils import read_json, write_json


@dataclass(frozen=True)
class SearchConfig:
    work_dir: Path
    seed: int = 13
    dirichlet_concentration: float = 64.0
    random_candidates: int = 8
    top_k: int = 3
    local_refinements: int = 4
    train_token_budget: int = 10_000_000
    context_length: int = 512
    proxy_epochs: int = 1
    batch_size: int = 8


def search_mixtures(config: SearchConfig) -> dict:
    layout = PipelineLayout(config.work_dir).ensure()
    baseline_data = read_json(layout.baseline_mixture_path)
    if not isinstance(baseline_data, dict):
        raise ValueError("Baseline mixture file was malformed.")
    baseline_weights = {int(key): float(value) for key, value in baseline_data["weights"].items()}
    cluster_rows = _load_cluster_rows(layout.cluster_manifest_dir)
    val_texts = _load_validation_texts(layout.materialized_dir)
    if not val_texts:
        raise ValueError("Validation set is empty. Run scan/chunk/materialize first.")

    rng = np.random.default_rng(config.seed)
    candidate_weights: list[tuple[str, dict[int, float]]] = [("baseline", baseline_weights)]
    cluster_ids = sorted(baseline_weights)
    baseline_vector = np.array([baseline_weights[cluster_id] for cluster_id in cluster_ids], dtype=np.float64)
    alpha = np.clip(baseline_vector * config.dirichlet_concentration, 1e-3, None)
    for idx in range(config.random_candidates):
        sampled = rng.dirichlet(alpha)
        candidate_weights.append((f"random-{idx:02d}", _vector_to_weights(cluster_ids, sampled)))

    proxy_config = ProxyTrainConfig(
        train_token_budget=config.train_token_budget,
        context_length=config.context_length,
        batch_size=config.batch_size,
        epochs=config.proxy_epochs,
        seed=config.seed,
    )

    results = []
    baseline_ppl = None
    for name, weights in candidate_weights:
        result = _run_candidate(name, weights, cluster_rows, val_texts, layout, config.seed, proxy_config, baseline_ppl)
        results.append(result)
        if name == "baseline":
            baseline_ppl = result["val_perplexity"]

    top_results = sorted(results[1:], key=lambda row: row["val_perplexity"])[: config.top_k]
    refinement_candidates = _make_refinements(
        top_results=top_results,
        cluster_ids=cluster_ids,
        rng=rng,
        total=config.local_refinements,
    )
    for name, weights in refinement_candidates:
        results.append(_run_candidate(name, weights, cluster_rows, val_texts, layout, config.seed, proxy_config, baseline_ppl))

    ranked = sorted(
        results,
        key=lambda row: (
            row["val_perplexity"],
            _entropy_distance(row["weights"], baseline_weights),
        ),
    )
    winner = ranked[0]
    summary = {
        "baseline": baseline_data,
        "results": ranked,
        "winner": winner,
    }
    write_json(layout.search_summary_path, summary)
    return summary


def _run_candidate(
    name: str,
    weights: dict[int, float],
    cluster_rows: dict[int, list[dict]],
    val_texts: list[str],
    layout: PipelineLayout,
    seed: int,
    proxy_config: ProxyTrainConfig,
    baseline_ppl: float | None,
) -> dict:
    manifest_path = layout.mixture_manifest_dir / f"{name}.jsonl.zst"
    sampled_rows, train_texts, train_tokens = _sample_training_rows(
        cluster_rows=cluster_rows,
        weights=weights,
        seed=seed,
        token_budget=proxy_config.train_token_budget,
    )
    with JsonlZstWriter(manifest_path) as writer:
        writer.write_many(sampled_rows)
    metrics = train_proxy_gpt2(
        train_texts=train_texts,
        val_texts=val_texts,
        config=proxy_config,
        baseline_val_perplexity=baseline_ppl,
    )
    return {
        "name": name,
        "weights": {str(key): value for key, value in sorted(weights.items())},
        "manifest_path": str(manifest_path),
        "train_rows": len(sampled_rows),
        "train_tokens": train_tokens,
        **metrics,
    }


def _sample_training_rows(
    cluster_rows: dict[int, list[dict]],
    weights: dict[int, float],
    seed: int,
    token_budget: int,
) -> tuple[list[dict], list[str], int]:
    rng = np.random.default_rng(seed + int(sum(weights.keys())))
    cluster_ids = sorted(weights)
    probs = np.array([weights[cluster_id] for cluster_id in cluster_ids], dtype=np.float64)
    probs = probs / probs.sum()
    sampled_rows = []
    train_texts = []
    consumed = 0
    available_train_rows = {
        cluster_id: [row for row in cluster_rows.get(cluster_id, []) if row["split"] == "train"]
        for cluster_id in cluster_ids
    }
    while consumed < token_budget:
        cluster_id = int(rng.choice(cluster_ids, p=probs))
        bucket = available_train_rows.get(cluster_id) or []
        if not bucket:
            break
        row = bucket[int(rng.integers(0, len(bucket)))]
        sampled_rows.append(row)
        train_texts.append(row["text"])
        consumed += int(row["n_tokens"])
    return sampled_rows, train_texts, consumed


def _load_cluster_rows(cluster_manifest_dir: Path) -> dict[int, list[dict]]:
    cluster_rows = {}
    for path in sorted(cluster_manifest_dir.glob("cluster-*.jsonl.zst")):
        rows = list(iter_jsonl_zst(path))
        if rows:
            cluster_rows[int(rows[0]["cluster_id"])] = rows
    return cluster_rows


def _load_validation_texts(materialized_dir: Path) -> list[str]:
    texts = []
    for path in sorted(materialized_dir.glob("*.materialized.jsonl.zst")):
        for row in iter_jsonl_zst(path):
            if row["split"] == "val":
                texts.append(row["text"])
    return texts


def _vector_to_weights(cluster_ids: list[int], vector: np.ndarray) -> dict[int, float]:
    return {cluster_id: float(value) for cluster_id, value in zip(cluster_ids, vector, strict=True)}


def _make_refinements(
    top_results: list[dict],
    cluster_ids: list[int],
    rng: np.random.Generator,
    total: int,
) -> list[tuple[str, dict[int, float]]]:
    refinements = []
    if not top_results:
        return refinements
    for idx in range(total):
        anchor = top_results[idx % len(top_results)]
        vector = np.array([anchor["weights"][str(cluster_id)] for cluster_id in cluster_ids], dtype=np.float64)
        alpha = np.clip(vector * 256.0, 1e-3, None)
        sampled = rng.dirichlet(alpha)
        refinements.append((f"refine-{idx:02d}", _vector_to_weights(cluster_ids, sampled)))
    return refinements


def _entropy_distance(weights: dict[str, float] | dict[int, float], baseline: dict[int, float]) -> float:
    total = 0.0
    for cluster_id, baseline_weight in baseline.items():
        current_weight = float(weights[str(cluster_id)] if isinstance(next(iter(weights)), str) else weights[cluster_id])
        total += abs(_safe_entropy(current_weight) - _safe_entropy(baseline_weight))
    return total


def _safe_entropy(prob: float) -> float:
    if prob <= 0.0:
        return 0.0
    return -prob * math.log(prob)
