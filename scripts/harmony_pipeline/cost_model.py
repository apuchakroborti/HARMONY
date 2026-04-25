from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class PlanCost:
    plan_name: str
    node_comp_load: Dict[int, float] = field(default_factory=dict)
    total_comp: float = 0.0
    total_comm: float = 0.0
    total_query_cost: float = 0.0
    imbalance: float = 0.0
    total_cost: float = 0.0


class CostModel:
    def __init__(self, num_nodes: int, alpha: float, comm_weight: float) -> None:
        self.num_nodes = num_nodes
        self.alpha = alpha
        self.comm_weight = comm_weight

    def finalize(self, plan_name: str, node_comp_load: Dict[int, float], total_comp: float, total_comm_bytes: float) -> PlanCost:
        loads = np.zeros(self.num_nodes, dtype=np.float64)
        for nid, load in node_comp_load.items():
            if 0 <= nid < self.num_nodes:
                loads[nid] = load

        mean_load = float(np.mean(loads))
        imbalance = float(np.mean((loads - mean_load) ** 2))
        total_comm = float(total_comm_bytes * self.comm_weight)
        total_query_cost = float(total_comp + total_comm)
        total_cost = float(total_query_cost + self.alpha * imbalance)

        return PlanCost(
            plan_name=plan_name,
            node_comp_load={int(k): float(v) for k, v in node_comp_load.items()},
            total_comp=float(total_comp),
            total_comm=total_comm,
            total_query_cost=total_query_cost,
            imbalance=imbalance,
            total_cost=total_cost,
        )
