#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from harmony_pipeline.data_io import compute_ground_truth_topk, read_fvecs


def write_fvecs(path: Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=np.float32, order="C")
    if arr.ndim != 2:
        raise ValueError("fvecs output must be 2D")
    path.parent.mkdir(parents=True, exist_ok=True)
    dim = np.int32(arr.shape[1])
    with path.open("wb") as f:
        for row in arr:
            np.array([dim], dtype=np.int32).tofile(f)
            row.astype(np.float32, copy=False).tofile(f)


def write_ivecs(path: Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=np.int32, order="C")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("ivecs output must be 1D or 2D")
    path.parent.mkdir(parents=True, exist_ok=True)
    dim = np.int32(arr.shape[1])
    with path.open("wb") as f:
        for row in arr:
            np.array([dim], dtype=np.int32).tofile(f)
            row.astype(np.int32, copy=False).tofile(f)


def maybe_limit(arr: np.ndarray, limit: int | None) -> np.ndarray:
    if limit is None or limit <= 0 or limit >= arr.shape[0]:
        return arr
    return arr[:limit].copy()


def load_or_split_vectors(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    if args.base_fvecs and args.query_fvecs:
        base = read_fvecs(args.base_fvecs)
        query = read_fvecs(args.query_fvecs)
    elif args.input_fvecs:
        full = read_fvecs(args.input_fvecs)
        if args.query_count <= 0 or args.query_count >= full.shape[0]:
            raise ValueError("--query-count must be between 1 and total_vectors-1 when using --input-fvecs")
        rng = np.random.default_rng(args.seed)
        picked = rng.choice(full.shape[0], size=args.query_count, replace=False)
        picked_mask = np.zeros(full.shape[0], dtype=bool)
        picked_mask[picked] = True
        query = full[picked_mask].copy()
        base = full[~picked_mask].copy()
    else:
        raise ValueError("provide either --input-fvecs or both --base-fvecs and --query-fvecs")

    base = maybe_limit(base, args.base_limit)
    query = maybe_limit(query, args.query_limit)
    return base, query


def build_centroids_and_labels(base: np.ndarray, n_clusters: int, seed: int, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    if n_clusters <= 1:
        raise ValueError("--num-centroids must be > 1")
    if n_clusters > base.shape[0]:
        raise ValueError("--num-centroids cannot exceed number of base vectors")

    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=batch_size,
        n_init=10,
    )
    labels = kmeans.fit_predict(base).astype(np.int32)
    centroids = kmeans.cluster_centers_.astype(np.float32)
    return centroids, labels


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate cifar60k-style base/query/groundtruth/centroid/cluster-id artifacts."
    )
    ap.add_argument("--input-fvecs", help="Single source .fvecs file to split into base/query.")
    ap.add_argument("--base-fvecs", help="Existing base .fvecs file.")
    ap.add_argument("--query-fvecs", help="Existing query .fvecs file.")
    ap.add_argument("--output-dir", default="data/cifar60k")
    ap.add_argument("--dataset-prefix", default="cifar60k")
    ap.add_argument("--query-count", type=int, default=1000, help="Used only with --input-fvecs.")
    ap.add_argument("--groundtruth-k", type=int, default=100)
    ap.add_argument("--num-centroids", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kmeans-batch-size", type=int, default=4096)
    ap.add_argument("--base-limit", type=int, default=0, help="Optional cap for verification runs.")
    ap.add_argument("--query-limit", type=int, default=0, help="Optional cap for verification runs.")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    prefix = args.dataset_prefix

    base, query = load_or_split_vectors(args)
    if args.groundtruth_k <= 0 or args.groundtruth_k > base.shape[0]:
        raise ValueError("--groundtruth-k must be between 1 and number of base vectors")

    groundtruth = compute_ground_truth_topk(base, query, args.groundtruth_k)
    centroids, labels = build_centroids_and_labels(
        base=base,
        n_clusters=args.num_centroids,
        seed=args.seed,
        batch_size=args.kmeans_batch_size,
    )

    base_path = out_dir / f"{prefix}_base.fvecs"
    query_path = out_dir / f"{prefix}_query.fvecs"
    gt_path = out_dir / f"{prefix}_groundtruth.ivecs"
    centroid_path = out_dir / f"{prefix}_centroid_{args.num_centroids}.fvecs"
    cluster_path = out_dir / f"{prefix}_cluster_id_{args.num_centroids}.ivecs"

    write_fvecs(base_path, base)
    write_fvecs(query_path, query)
    write_ivecs(gt_path, groundtruth)
    write_fvecs(centroid_path, centroids)
    write_ivecs(cluster_path, labels)

    print("artifact generation complete")
    print(f"base vectors:      {base.shape} -> {base_path}")
    print(f"query vectors:     {query.shape} -> {query_path}")
    print(f"ground truth:      {groundtruth.shape} -> {gt_path}")
    print(f"centroids:         {centroids.shape} -> {centroid_path}")
    print(f"cluster ids:       {labels.shape} -> {cluster_path}")


if __name__ == "__main__":
    main()
