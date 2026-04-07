from __future__ import annotations

import argparse
import json
from pathlib import Path

from climb_local.chunking import ChunkConfig, chunk_corpus
from climb_local.clustering import ClusterAssignConfig, ClusterFitConfig, assign_clusters, fit_clusters
from climb_local.corpus import ScanConfig, scan_corpus
from climb_local.embeddings import EmbedConfig, embed_chunks
from climb_local.materialize import MaterializeConfig, materialize_clusters
from climb_local.search import SearchConfig, search_mixtures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="climb-local", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="Scan a corpus and create a deterministic record manifest.")
    scan.add_argument("--input-dir", required=True, type=Path)
    scan.add_argument("--work-dir", required=True, type=Path)
    scan.add_argument("--validation-fraction", type=float, default=0.002)
    scan.add_argument("--seed", type=int, default=13)
    scan.set_defaults(func=_run_scan)

    chunk = subparsers.add_parser("chunk", help="Chunk records into fixed GPT-2 token windows.")
    chunk.add_argument("--work-dir", required=True, type=Path)
    chunk.add_argument("--chunk-tokens", type=int, default=512)
    chunk.add_argument("--overlap-tokens", type=int, default=64)
    chunk.add_argument("--min-chunk-tokens", type=int, default=128)
    chunk.set_defaults(func=_run_chunk)

    embed = subparsers.add_parser("embed", help="Embed chunk windows into vector memmaps.")
    embed.add_argument("--work-dir", required=True, type=Path)
    embed.add_argument(
        "--backend",
        choices=["hash", "sentence-transformers", "transformers-auto"],
        default="sentence-transformers",
    )
    embed.add_argument("--model-name", default="jinaai/jina-embeddings-v2-base-code")
    embed.add_argument("--batch-size", type=int, default=32)
    embed.add_argument("--dtype", choices=["float16", "float32"], default="float32")
    embed.add_argument("--device", default="auto")
    embed.add_argument("--hash-dim", type=int, default=256)
    embed.set_defaults(func=_run_embed)

    cluster_fit = subparsers.add_parser("cluster-fit", help="Fit PCA and KMeans on training embeddings.")
    cluster_fit.add_argument("--work-dir", required=True, type=Path)
    cluster_fit.add_argument("--clusters", type=int, default=32)
    cluster_fit.add_argument("--pca-dims", type=int, default=128)
    cluster_fit.add_argument("--max-samples", type=int, default=2_000_000)
    cluster_fit.add_argument("--batch-size", type=int, default=4096)
    cluster_fit.add_argument("--seed", type=int, default=13)
    cluster_fit.set_defaults(func=_run_cluster_fit)

    cluster_assign = subparsers.add_parser("cluster-assign", help="Assign cluster IDs to all embeddings.")
    cluster_assign.add_argument("--work-dir", required=True, type=Path)
    cluster_assign.add_argument("--batch-size", type=int, default=8192)
    cluster_assign.add_argument("--device", default="auto")
    cluster_assign.set_defaults(func=_run_cluster_assign)

    materialize = subparsers.add_parser("materialize", help="Write chunk-level cluster shards and manifests.")
    materialize.add_argument("--work-dir", required=True, type=Path)
    materialize.set_defaults(func=_run_materialize)

    search = subparsers.add_parser("search", help="Run CLIMB-like mixture search with a proxy GPT model.")
    search.add_argument("--work-dir", required=True, type=Path)
    search.add_argument("--seed", type=int, default=13)
    search.add_argument("--dirichlet-concentration", type=float, default=64.0)
    search.add_argument("--random-candidates", type=int, default=8)
    search.add_argument("--top-k", type=int, default=3)
    search.add_argument("--local-refinements", type=int, default=4)
    search.add_argument("--train-token-budget", type=int, default=10_000_000)
    search.add_argument("--context-length", type=int, default=512)
    search.add_argument("--proxy-epochs", type=int, default=1)
    search.add_argument("--batch-size", type=int, default=8)
    search.set_defaults(func=_run_search)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = args.func(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _run_scan(args) -> dict:
    return scan_corpus(
        ScanConfig(
            input_dir=args.input_dir,
            work_dir=args.work_dir,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
        )
    )


def _run_chunk(args) -> dict:
    return chunk_corpus(
        ChunkConfig(
            work_dir=args.work_dir,
            chunk_tokens=args.chunk_tokens,
            overlap_tokens=args.overlap_tokens,
            min_chunk_tokens=args.min_chunk_tokens,
        )
    )


def _run_embed(args) -> dict:
    return embed_chunks(
        EmbedConfig(
            work_dir=args.work_dir,
            backend=args.backend,
            model_name=args.model_name,
            batch_size=args.batch_size,
            dtype=args.dtype,
            device=args.device,
            hash_dim=args.hash_dim,
        )
    )


def _run_cluster_fit(args) -> dict:
    return fit_clusters(
        ClusterFitConfig(
            work_dir=args.work_dir,
            clusters=args.clusters,
            pca_dims=args.pca_dims,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    )


def _run_cluster_assign(args) -> dict:
    return assign_clusters(
        ClusterAssignConfig(work_dir=args.work_dir, batch_size=args.batch_size, device=args.device)
    )


def _run_materialize(args) -> dict:
    return materialize_clusters(MaterializeConfig(work_dir=args.work_dir))


def _run_search(args) -> dict:
    return search_mixtures(
        SearchConfig(
            work_dir=args.work_dir,
            seed=args.seed,
            dirichlet_concentration=args.dirichlet_concentration,
            random_candidates=args.random_candidates,
            top_k=args.top_k,
            local_refinements=args.local_refinements,
            train_token_budget=args.train_token_budget,
            context_length=args.context_length,
            proxy_epochs=args.proxy_epochs,
            batch_size=args.batch_size,
        )
    )
