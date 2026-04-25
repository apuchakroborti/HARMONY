#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_fvecs(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"empty file: {path}")
    dim = int(raw[0])
    stride = dim + 1
    if raw.size % stride != 0:
        raise ValueError(f"corrupt fvecs: {path}")
    mat = raw.reshape(-1, stride)
    if not np.all(mat[:, 0] == dim):
        raise ValueError(f"inconsistent dims in {path}")
    return mat[:, 1:].view(np.float32).copy()


def write_queries_bin(path: Path, q: np.ndarray) -> None:
    q = np.asarray(q, dtype=np.float32)
    with path.open("wb") as f:
        np.array([q.shape[0], q.shape[1]], dtype=np.int32).tofile(f)
        q.tofile(f)


def write_gt_bin(path: Path, gt: np.ndarray) -> None:
    gt = np.asarray(gt, dtype=np.int32)
    with path.open("wb") as f:
        np.array([gt.shape[0], gt.shape[1]], dtype=np.int32).tofile(f)
        gt.tofile(f)


def compute_topk(base: np.ndarray, queries: np.ndarray, topk: int) -> np.ndarray:
    out = np.empty((queries.shape[0], topk), dtype=np.int32)
    bnorm = np.sum(base * base, axis=1)
    for i, q in enumerate(queries):
        d = bnorm + np.sum(q * q) - 2.0 * (base @ q)
        idx = np.argpartition(d, topk - 1)[:topk]
        idx = idx[np.argsort(d[idx])]
        out[i] = idx
    return out


def nearest_centroid_ids(queries: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    qn = np.sum(queries * queries, axis=1, keepdims=True)
    cn = np.sum(centroids * centroids, axis=1)[None, :]
    d = qn + cn - 2.0 * (queries @ centroids.T)
    return np.argmin(d, axis=1).astype(np.int32)


def assign_vec_part_from_centroid(nearest_centroid: np.ndarray, vec_parts: int) -> np.ndarray:
    return (nearest_centroid % vec_parts).astype(np.int32)


def write_distribution_csv(path: Path, vec_part: np.ndarray, vec_parts: int) -> None:
    counts = np.bincount(vec_part, minlength=vec_parts)
    total = max(1, int(counts.sum()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["vec_part", "query_count", "query_ratio"])
        for i, c in enumerate(counts.tolist()):
            w.writerow([i, c, c / total])


def write_cluster_distribution_csv(path: Path, nearest_centroid: np.ndarray) -> None:
    uniq, cnt = np.unique(nearest_centroid, return_counts=True)
    total = max(1, int(cnt.sum()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cluster_id", "query_count", "query_ratio"])
        for c, n in zip(uniq.tolist(), cnt.tolist()):
            w.writerow([c, n, n / total])


def save_workload(
    out_dir: Path,
    name: str,
    query_ids: np.ndarray,
    queries: np.ndarray,
    gt: np.ndarray,
    vec_part: np.ndarray,
    nearest_centroid: np.ndarray,
    vec_parts: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_queries_bin(out_dir / "queries.bin", queries)
    write_gt_bin(out_dir / "gt_topk.bin", gt)
    np.savetxt(out_dir / "query_ids.txt", query_ids.astype(np.int32), fmt="%d")
    with (out_dir / "workload_meta.json").open("w", encoding="utf-8") as f:
        json.dump({"workload": name, "nq": int(queries.shape[0]), "dim": int(queries.shape[1])}, f, indent=2)
    write_distribution_csv(out_dir / "query_distribution.csv", vec_part, vec_parts)
    write_cluster_distribution_csv(out_dir / "query_cluster_distribution.csv", nearest_centroid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--output-root", default="outputs/harmony_skew")
    ap.add_argument("--nq", type=int, default=100)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vec-parts-ref", type=int, default=8)

    ap.add_argument("--skew-mode", choices=["cluster_iter", "vec_part_hot"], default="cluster_iter")
    ap.add_argument("--skew-ratio", type=float, default=0.85)
    ap.add_argument("--hot-vec-part", type=int, default=-1)
    ap.add_argument("--skew-clusters", type=int, default=10)
    ap.add_argument("--queries-per-cluster", type=int, default=10)

    args = ap.parse_args()

    ddir = Path(args.dataset_dir)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    base = read_fvecs(ddir / "cifar60k_base.fvecs")
    all_q = read_fvecs(ddir / "cifar60k_query.fvecs")
    centroids = read_fvecs(ddir / "cifar60k_centroid_128.fvecs")

    rng = np.random.default_rng(args.seed)
    if args.nq > all_q.shape[0]:
        raise ValueError("nq exceeds available query count")

    all_nearest_centroid = nearest_centroid_ids(all_q, centroids)
    all_vp = assign_vec_part_from_centroid(all_nearest_centroid, args.vec_parts_ref)

    # Balanced workload: 100 random from all query vectors.
    balanced_ids = rng.choice(all_q.shape[0], size=args.nq, replace=False)
    balanced_q = all_q[balanced_ids]
    balanced_gt = compute_topk(base, balanced_q, args.topk)
    balanced_centroid = all_nearest_centroid[balanced_ids]
    balanced_vp = all_vp[balanced_ids]

    selected_clusters: list[int] = []
    hot = args.hot_vec_part

    if args.skew_mode == "cluster_iter":
        expected = args.skew_clusters * args.queries_per_cluster
        if expected != args.nq:
            raise ValueError(
                f"cluster_iter expects nq=skew_clusters*queries_per_cluster; got nq={args.nq}, "
                f"clusters={args.skew_clusters}, qpc={args.queries_per_cluster}"
            )

        centroid_ids = np.arange(centroids.shape[0], dtype=np.int32)
        rng.shuffle(centroid_ids)
        selected_clusters = centroid_ids[: args.skew_clusters].tolist()

        picks = []
        for cid in selected_clusters:
            pool = np.where(all_nearest_centroid == cid)[0]
            if pool.size == 0:
                pool = np.arange(all_q.shape[0], dtype=np.int64)
            chosen = rng.choice(pool, size=args.queries_per_cluster, replace=(args.queries_per_cluster > pool.size))
            picks.append(chosen)

        skew_ids = np.concatenate(picks)
        rng.shuffle(skew_ids)
    else:
        if hot < 0:
            hot = int(np.argmax(np.bincount(all_vp, minlength=args.vec_parts_ref)))
        hot_pool = np.where(all_vp == hot)[0]
        cold_pool = np.where(all_vp != hot)[0]

        n_hot = int(round(args.skew_ratio * args.nq))
        n_hot = max(1, min(args.nq, n_hot))
        n_cold = args.nq - n_hot

        hot_ids = rng.choice(hot_pool, size=n_hot, replace=(n_hot > hot_pool.size))
        cold_ids = rng.choice(cold_pool, size=n_cold, replace=(n_cold > cold_pool.size)) if n_cold > 0 else np.array([], dtype=np.int64)
        skew_ids = np.concatenate([hot_ids, cold_ids])
        rng.shuffle(skew_ids)

    skew_q = all_q[skew_ids]
    skew_gt = compute_topk(base, skew_q, args.topk)
    skew_centroid = all_nearest_centroid[skew_ids]
    skew_vp = all_vp[skew_ids]

    save_workload(
        out_root / "balanced",
        "balanced",
        balanced_ids,
        balanced_q,
        balanced_gt,
        balanced_vp,
        balanced_centroid,
        args.vec_parts_ref,
    )
    save_workload(
        out_root / "skew",
        "skew",
        skew_ids,
        skew_q,
        skew_gt,
        skew_vp,
        skew_centroid,
        args.vec_parts_ref,
    )

    with (out_root / "generation_meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_dir": str(ddir.resolve()),
                "nq": args.nq,
                "topk": args.topk,
                "seed": args.seed,
                "vec_parts_ref": args.vec_parts_ref,
                "skew_mode": args.skew_mode,
                "skew_ratio": args.skew_ratio,
                "hot_vec_part": hot,
                "skew_clusters": args.skew_clusters,
                "queries_per_cluster": args.queries_per_cluster,
                "selected_clusters": selected_clusters,
            },
            f,
            indent=2,
        )

    if args.skew_mode == "cluster_iter":
        print(
            f"generated workloads in {out_root} "
            f"(cluster_iter: clusters={args.skew_clusters}, per_cluster={args.queries_per_cluster})"
        )
    else:
        print(f"generated workloads in {out_root} (hot_vec_part={hot}, skew_ratio={args.skew_ratio})")


if __name__ == "__main__":
    main()
