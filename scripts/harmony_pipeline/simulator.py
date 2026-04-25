from __future__ import annotations

import queue
import random
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .cost_model import CostModel, PlanCost
from .data_io import split_ranges


@dataclass
class QueryMessage:
    query_id: int
    query_vec: np.ndarray
    candidate_ids: np.ndarray
    partial_dists: np.ndarray
    threshold: float
    route: List[int]
    route_pos: int = 0
    comp_cost: float = 0.0
    comm_cost_bytes: float = 0.0
    stop: bool = False


@dataclass
class QueryResult:
    query_id: int
    topk_ids: np.ndarray
    latency_s: float
    comp_cost: float
    comm_cost_bytes: float


@dataclass
class PlanResult:
    plan_name: str
    cost: PlanCost
    qps: float
    recall_at_10: float
    query_results: List[QueryResult]


class Worker(threading.Thread):
    def __init__(
        self,
        node_id: int,
        dim_range: Tuple[int, int],
        vec_part_id: int,
        topk: int,
        base: np.ndarray,
        in_queue: "queue.Queue[QueryMessage]",
        all_queues: List["queue.Queue[QueryMessage]"],
        result_queue: "queue.Queue[QueryResult]",
        node_comp_load: Dict[int, float],
        node_comp_lock: threading.Lock,
    ) -> None:
        super().__init__(daemon=True)
        self.node_id = node_id
        self.dim_start, self.dim_end = dim_range
        self.vec_part_id = vec_part_id
        self.topk = topk
        self.base = base
        self.in_queue = in_queue
        self.all_queues = all_queues
        self.result_queue = result_queue
        self.node_comp_load = node_comp_load
        self.node_comp_lock = node_comp_lock

    def run(self) -> None:
        while True:
            msg = self.in_queue.get()
            if msg.stop:
                self.in_queue.task_done()
                break

            start = time.perf_counter()
            self._process_message(msg)
            end = time.perf_counter()

            msg.route_pos += 1
            if msg.route_pos >= len(msg.route):
                topk_ids = self._finalize(msg)
                self.result_queue.put(QueryResult(
                    query_id=msg.query_id,
                    topk_ids=topk_ids,
                    latency_s=end - start,
                    comp_cost=msg.comp_cost,
                    comm_cost_bytes=msg.comm_cost_bytes,
                ))
            else:
                next_node = msg.route[msg.route_pos]
                msg.comm_cost_bytes += float(msg.candidate_ids.size * (4 + 4))
                self.all_queues[next_node].put(msg)

            self.in_queue.task_done()

    def _process_message(self, msg: QueryMessage) -> None:
        if msg.candidate_ids.size == 0:
            return

        q_slice = msg.query_vec[self.dim_start:self.dim_end]
        local = self.base[msg.candidate_ids, self.dim_start:self.dim_end]
        diff = local - q_slice
        block_dist = np.sum(diff * diff, axis=1)
        msg.partial_dists += block_dist.astype(np.float32)

        comp_here = float(local.shape[0] * (self.dim_end - self.dim_start))
        msg.comp_cost += comp_here
        with self.node_comp_lock:
            self.node_comp_load[self.node_id] = self.node_comp_load.get(self.node_id, 0.0) + comp_here

        if msg.candidate_ids.size > self.topk:
            kth = np.partition(msg.partial_dists, self.topk - 1)[self.topk - 1]
            msg.threshold = min(msg.threshold, float(kth))

        keep = msg.partial_dists <= msg.threshold
        msg.candidate_ids = msg.candidate_ids[keep]
        msg.partial_dists = msg.partial_dists[keep]

    def _finalize(self, msg: QueryMessage) -> np.ndarray:
        if msg.candidate_ids.size == 0:
            return np.empty((0,), dtype=np.int32)
        k = min(self.topk, msg.candidate_ids.size)
        idx = np.argpartition(msg.partial_dists, k - 1)[:k]
        idx = idx[np.argsort(msg.partial_dists[idx])]
        return msg.candidate_ids[idx].astype(np.int32)


def prewarm_threshold(
    base: np.ndarray,
    query: np.ndarray,
    k: int,
    prewarm_size: int,
    rng: random.Random,
) -> float:
    n = base.shape[0]
    if n == 0:
        return float("inf")
    m = min(prewarm_size, n)
    sample_ids = np.array(rng.sample(range(n), m), dtype=np.int32)
    cand = base[sample_ids]
    diff = cand - query
    dists = np.sum(diff * diff, axis=1)
    if dists.size <= k:
        return float(np.max(dists))
    kth = np.partition(dists, k - 1)[k - 1]
    return float(kth)


def build_node_layout(dim: int, dim_parts: int, vec_parts: int) -> List[Tuple[int, Tuple[int, int], int]]:
    dim_ranges = split_ranges(dim, dim_parts)
    layout: List[Tuple[int, Tuple[int, int], int]] = []
    node_id = 0
    for v in range(vec_parts):
        for d in range(dim_parts):
            layout.append((node_id, dim_ranges[d], v))
            node_id += 1
    return layout


def run_plan(
    plan_name: str,
    base: np.ndarray,
    queries: np.ndarray,
    gt_top10: np.ndarray,
    query_vec_part: np.ndarray,
    base_vec_partitions: Dict[int, np.ndarray],
    dim_parts: int,
    vec_parts: int,
    topk: int,
    alpha: float,
    comm_weight: float,
    prewarm_size: int,
    seed: int,
) -> PlanResult:
    n_workers = dim_parts * vec_parts
    layout = build_node_layout(base.shape[1], dim_parts, vec_parts)

    all_queues: List[queue.Queue[QueryMessage]] = [queue.Queue() for _ in range(n_workers)]
    result_queue: "queue.Queue[QueryResult]" = queue.Queue()
    node_comp_load: Dict[int, float] = {}
    node_comp_lock = threading.Lock()

    workers: List[Worker] = []
    for node_id, dim_range, vec_pid in layout:
        w = Worker(
            node_id=node_id,
            dim_range=dim_range,
            vec_part_id=vec_pid,
            topk=topk,
            base=base,
            in_queue=all_queues[node_id],
            all_queues=all_queues,
            result_queue=result_queue,
            node_comp_load=node_comp_load,
            node_comp_lock=node_comp_lock,
        )
        workers.append(w)

    for w in workers:
        w.start()

    rng = random.Random(seed)
    wall_start = time.perf_counter()

    for qid in range(queries.shape[0]):
        q = queries[qid]
        vpart = int(query_vec_part[qid])
        candidate_ids = base_vec_partitions[vpart]
        partial = np.zeros(candidate_ids.shape[0], dtype=np.float32)
        route = [vpart * dim_parts + d for d in range(dim_parts)]
        thresh = prewarm_threshold(base[candidate_ids], q, topk, prewarm_size, rng)
        msg = QueryMessage(
            query_id=qid,
            query_vec=q,
            candidate_ids=candidate_ids.copy(),
            partial_dists=partial,
            threshold=thresh,
            route=route,
            route_pos=0,
        )
        all_queues[route[0]].put(msg)

    query_results: List[QueryResult] = []
    for _ in range(queries.shape[0]):
        query_results.append(result_queue.get())

    wall_end = time.perf_counter()
    total_s = max(1e-9, wall_end - wall_start)
    qps = float(queries.shape[0] / total_s)

    # graceful stop
    for q in all_queues:
        q.put(QueryMessage(
            query_id=-1,
            query_vec=np.empty((0,), dtype=np.float32),
            candidate_ids=np.empty((0,), dtype=np.int32),
            partial_dists=np.empty((0,), dtype=np.float32),
            threshold=float("inf"),
            route=[],
            stop=True,
        ))
    for w in workers:
        w.join()

    by_id = sorted(query_results, key=lambda r: r.query_id)
    hit = 0
    total = 0
    total_comp = 0.0
    total_comm_bytes = 0.0
    for r in by_id:
        approx = set(r.topk_ids.tolist())
        gt = set(gt_top10[r.query_id].tolist())
        hit += len(approx & gt)
        total += topk
        total_comp += r.comp_cost
        total_comm_bytes += r.comm_cost_bytes
    recall = float(hit / max(1, total))

    cost = CostModel(num_nodes=n_workers, alpha=alpha, comm_weight=comm_weight).finalize(
        plan_name=plan_name,
        node_comp_load=node_comp_load,
        total_comp=total_comp,
        total_comm_bytes=total_comm_bytes,
    )

    return PlanResult(
        plan_name=plan_name,
        cost=cost,
        qps=qps,
        recall_at_10=recall,
        query_results=by_id,
    )
