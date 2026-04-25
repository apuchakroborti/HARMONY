#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np

from harmony_pipeline.data_io import (
    assign_queries_to_vec_parts,
    build_base_vec_partitions,
    compute_ground_truth_topk,
    load_json,
    read_fvecs,
    read_ivecs,
    save_json,
)
from harmony_pipeline.simulator import run_plan


DEFAULT_DATASET = Path("/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k")
DEFAULT_OUT = Path("outputs/harmony")


def parse_plan(s: str) -> Tuple[int, int]:
    x = s.lower().replace(" ", "")
    if "x" not in x:
        raise ValueError(f"bad plan format '{s}', expected like 3x2")
    a, b = x.split("x", 1)
    dim_parts = int(a)
    vec_parts = int(b)
    if dim_parts <= 0 or vec_parts <= 0:
        raise ValueError(f"invalid plan {s}")
    return dim_parts, vec_parts


def stage_prepare(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = read_fvecs(Path(args.dataset_dir) / "cifar60k_base.fvecs")
    all_queries = read_fvecs(Path(args.dataset_dir) / "cifar60k_query.fvecs")
    centroids = read_fvecs(Path(args.dataset_dir) / "cifar60k_centroid_128.fvecs")
    cluster_ids = read_ivecs(Path(args.dataset_dir) / "cifar60k_cluster_id_128.ivecs")

    rng = np.random.default_rng(args.seed)
    if args.nq > all_queries.shape[0]:
        raise ValueError(f"nq={args.nq} exceeds available queries={all_queries.shape[0]}")
    picked = rng.choice(all_queries.shape[0], size=args.nq, replace=False)
    queries = all_queries[picked].astype(np.float32)
    gt_top10 = compute_ground_truth_topk(base, queries, args.topk)

    np.save(out_dir / "query_ids.npy", picked.astype(np.int32))
    np.save(out_dir / "queries.npy", queries)
    np.save(out_dir / "gt_top10.npy", gt_top10)

    prep_meta = {
        "dataset_dir": str(Path(args.dataset_dir).resolve()),
        "base_shape": [int(base.shape[0]), int(base.shape[1])],
        "queries_shape": [int(queries.shape[0]), int(queries.shape[1])],
        "centroids_shape": [int(centroids.shape[0]), int(centroids.shape[1])],
        "cluster_ids_shape": list(cluster_ids.shape),
        "nq": int(args.nq),
        "topk": int(args.topk),
        "seed": int(args.seed),
    }
    save_json(out_dir / "prepare_meta.json", prep_meta)
    print(f"prepare done: saved queries and gt in {out_dir}")


def load_prepared(output_dir: Path):
    meta = load_json(output_dir / "prepare_meta.json")
    queries = np.load(output_dir / "queries.npy")
    gt_top10 = np.load(output_dir / "gt_top10.npy")
    return meta, queries, gt_top10


def stage_evaluate(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    meta, queries, gt_top10 = load_prepared(out_dir)

    base = read_fvecs(Path(args.dataset_dir) / "cifar60k_base.fvecs")
    centroids = read_fvecs(Path(args.dataset_dir) / "cifar60k_centroid_128.fvecs")
    cluster_ids = read_ivecs(Path(args.dataset_dir) / "cifar60k_cluster_id_128.ivecs")

    plans = [parse_plan(p) for p in args.plans]

    rows = []
    best = None

    for dim_parts, vec_parts in plans:
        workers = dim_parts * vec_parts
        if workers != args.num_workers:
            print(f"skip plan {dim_parts}x{vec_parts}: workers={workers} != expected {args.num_workers}")
            continue

        _, q_vec_part = assign_queries_to_vec_parts(queries, centroids, vec_parts)
        base_partitions = build_base_vec_partitions(base.shape[0], cluster_ids, vec_parts)
        plan_name = f"D{dim_parts}_V{vec_parts}"

        res = run_plan(
            plan_name=plan_name,
            base=base,
            queries=queries,
            gt_top10=gt_top10,
            query_vec_part=q_vec_part,
            base_vec_partitions=base_partitions,
            dim_parts=dim_parts,
            vec_parts=vec_parts,
            topk=args.topk,
            alpha=args.alpha,
            comm_weight=args.comm_weight,
            prewarm_size=args.prewarm_size,
            seed=args.seed,
        )

        row = {
            "plan": plan_name,
            "dim_parts": dim_parts,
            "vec_parts": vec_parts,
            "total_comp": res.cost.total_comp,
            "total_comm": res.cost.total_comm,
            "imbalance": res.cost.imbalance,
            "total_cost": res.cost.total_cost,
            "qps": res.qps,
            "recall_at_10": res.recall_at_10,
        }
        rows.append(row)
        if best is None or row["total_cost"] < best["total_cost"]:
            best = row

        save_json(out_dir / f"node_load_{plan_name}.json", {
            "plan": plan_name,
            "node_comp_load": res.cost.node_comp_load,
        })
        print(f"plan {plan_name}: total_cost={row['total_cost']:.4f}, qps={row['qps']:.2f}, recall@10={row['recall_at_10']:.4f}")

    if not rows:
        raise RuntimeError("no plan was evaluated")

    with (out_dir / "plan_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    save_json(out_dir / "best_plan.json", best)
    print(f"evaluate done: best plan={best['plan']} total_cost={best['total_cost']:.4f}")


def stage_final(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    _, queries, gt_top10 = load_prepared(out_dir)
    best = load_json(out_dir / "best_plan.json")

    base = read_fvecs(Path(args.dataset_dir) / "cifar60k_base.fvecs")
    centroids = read_fvecs(Path(args.dataset_dir) / "cifar60k_centroid_128.fvecs")
    cluster_ids = read_ivecs(Path(args.dataset_dir) / "cifar60k_cluster_id_128.ivecs")

    dim_parts = int(best["dim_parts"])
    vec_parts = int(best["vec_parts"])

    _, q_vec_part = assign_queries_to_vec_parts(queries, centroids, vec_parts)
    base_partitions = build_base_vec_partitions(base.shape[0], cluster_ids, vec_parts)

    res = run_plan(
        plan_name=best["plan"],
        base=base,
        queries=queries,
        gt_top10=gt_top10,
        query_vec_part=q_vec_part,
        base_vec_partitions=base_partitions,
        dim_parts=dim_parts,
        vec_parts=vec_parts,
        topk=args.topk,
        alpha=args.alpha,
        comm_weight=args.comm_weight,
        prewarm_size=args.prewarm_size,
        seed=args.seed,
    )

    summary = {
        "plan": best["plan"],
        "dim_parts": dim_parts,
        "vec_parts": vec_parts,
        "qps": res.qps,
        "recall_at_10": res.recall_at_10,
        "total_cost": res.cost.total_cost,
        "total_comp": res.cost.total_comp,
        "total_comm": res.cost.total_comm,
        "imbalance": res.cost.imbalance,
    }
    save_json(out_dir / "final_metrics.json", summary)
    print(f"final done: plan={summary['plan']} qps={summary['qps']:.2f} recall@10={summary['recall_at_10']:.4f}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Harmony single-machine multi-node pipeline simulator")
    p.add_argument("--dataset-dir", type=str, default=str(DEFAULT_DATASET))
    p.add_argument("--output-dir", type=str, default=str(DEFAULT_OUT))
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--nq", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--alpha", type=float, default=1e-6)
    p.add_argument("--comm-weight", type=float, default=1.0)
    p.add_argument("--prewarm-size", type=int, default=256)
    p.add_argument(
        "--plans",
        nargs="+",
        default=["6x1", "3x2", "2x3", "1x6"],
        help="candidate plans as DIMxVEC, product must equal --num-workers",
    )
    p.add_argument("stage", choices=["prepare", "evaluate", "final", "all"])
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.stage in ("prepare", "all"):
        stage_prepare(args)
    if args.stage in ("evaluate", "all"):
        stage_evaluate(args)
    if args.stage in ("final", "all"):
        stage_final(args)


if __name__ == "__main__":
    main()
