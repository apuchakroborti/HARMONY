from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def read_fvecs(path: str | Path) -> np.ndarray:
    p = Path(path)
    raw = np.fromfile(p, dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"empty fvecs file: {p}")
    dim = int(raw[0])
    if dim <= 0:
        raise ValueError(f"invalid dimension {dim} in {p}")
    stride = dim + 1
    if raw.size % stride != 0:
        raise ValueError(f"corrupt fvecs file {p}: size {raw.size} not divisible by {stride}")
    mat = raw.reshape(-1, stride)
    if not np.all(mat[:, 0] == dim):
        raise ValueError(f"inconsistent dimensions in fvecs file: {p}")
    return mat[:, 1:].view(np.float32).copy()


def read_ivecs(path: str | Path) -> np.ndarray:
    p = Path(path)
    raw = np.fromfile(p, dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"empty ivecs file: {p}")
    dim = int(raw[0])
    if dim <= 0:
        raise ValueError(f"invalid dimension {dim} in {p}")
    stride = dim + 1
    if raw.size % stride != 0:
        raise ValueError(f"corrupt ivecs file {p}: size {raw.size} not divisible by {stride}")
    mat = raw.reshape(-1, stride)
    if not np.all(mat[:, 0] == dim):
        raise ValueError(f"inconsistent dimensions in ivecs file: {p}")
    return mat[:, 1:].copy()


def split_ranges(total: int, parts: int) -> list[Tuple[int, int]]:
    base = total // parts
    rem = total % parts
    out = []
    start = 0
    for i in range(parts):
        width = base + (1 if i < rem else 0)
        end = start + width
        out.append((start, end))
        start = end
    return out


def assign_queries_to_vec_parts(
    queries: np.ndarray,
    centroids: np.ndarray,
    vec_parts: int,
) -> Tuple[np.ndarray, np.ndarray]:
    q_norm = np.sum(queries * queries, axis=1, keepdims=True)
    c_norm = np.sum(centroids * centroids, axis=1)[None, :]
    dots = queries @ centroids.T
    dists = q_norm + c_norm - 2.0 * dots
    nearest_centroid = np.argmin(dists, axis=1).astype(np.int32)
    vec_part = (nearest_centroid % vec_parts).astype(np.int32)
    return nearest_centroid, vec_part


def build_base_vec_partitions(
    base_size: int,
    cluster_ids: np.ndarray,
    vec_parts: int,
) -> Dict[int, np.ndarray]:
    cluster_ids_flat = cluster_ids.reshape(-1).astype(np.int32)
    ids = np.arange(base_size, dtype=np.int32)

    # Some provided cluster-id files may not exactly match base size.
    # We keep known assignments and place the remainder with a stable hash.
    vec_bucket = np.empty(base_size, dtype=np.int32)
    known = min(base_size, cluster_ids_flat.size)
    vec_bucket[:known] = cluster_ids_flat[:known] % vec_parts
    if known < base_size:
        vec_bucket[known:] = ids[known:] % vec_parts

    partitions: Dict[int, np.ndarray] = {}
    for v in range(vec_parts):
        partitions[v] = ids[vec_bucket == v]
    return partitions


def compute_ground_truth_topk(base: np.ndarray, queries: np.ndarray, topk: int) -> np.ndarray:
    out = np.empty((queries.shape[0], topk), dtype=np.int32)
    base_norm = np.sum(base * base, axis=1)
    for i, q in enumerate(queries):
        q_norm = np.sum(q * q)
        dots = base @ q
        dists = base_norm + q_norm - 2.0 * dots
        idx = np.argpartition(dists, topk - 1)[:topk]
        idx = idx[np.argsort(dists[idx])]
        out[i] = idx.astype(np.int32)
    return out


def save_json(path: str | Path, obj: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
