#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(rows, key):
    return [float(r[key]) for r in rows]


def plot_cost_imbalance(balanced_rows, skew_rows, out_path: Path) -> None:
    plans = [r["plan"] for r in balanced_rows]
    b_cost = to_float(balanced_rows, "total_cost")
    s_cost = to_float(skew_rows, "total_cost")
    b_imb = to_float(balanced_rows, "imbalance")
    s_imb = to_float(skew_rows, "imbalance")

    x = list(range(len(plans)))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar([i - w / 2 for i in x], b_cost, width=w, label="Balanced")
    axes[0].bar([i + w / 2 for i in x], s_cost, width=w, label="Skew")
    axes[0].set_title("Total Cost by Plan")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(plans, rotation=20)
    axes[0].set_ylabel("Total Cost")
    axes[0].legend()

    axes[1].bar([i - w / 2 for i in x], b_imb, width=w, label="Balanced")
    axes[1].bar([i + w / 2 for i in x], s_imb, width=w, label="Skew")
    axes[1].set_title("Imbalance by Plan")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(plans, rotation=20)
    axes[1].set_ylabel("Imbalance")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def plot_node_load(fixed_rows, adaptive_rows, out_path: Path, title_suffix: str) -> None:
    fixed_rows = sorted(fixed_rows, key=lambda r: int(r["node_id"]))
    adaptive_rows = sorted(adaptive_rows, key=lambda r: int(r["node_id"]))

    ids = [int(r["node_id"]) for r in fixed_rows]
    fixed_load = [float(r["comp_load"]) for r in fixed_rows]
    adaptive_load = [float(r["comp_load"]) for r in adaptive_rows]

    x = list(range(len(ids)))
    w = 0.35

    plt.figure(figsize=(12, 5))
    plt.bar([i - w / 2 for i in x], fixed_load, width=w, label="Fixed Plan")
    plt.bar([i + w / 2 for i in x], adaptive_load, width=w, label="Adaptive Plan")
    plt.xticks(x, [str(i) for i in ids])
    plt.xlabel("Worker Node ID")
    plt.ylabel("Computation Load")
    plt.title(f"Node Load Under Skew Workload ({title_suffix})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)


def plot_fixed_vs_adaptive(rows, out_path: Path) -> None:
    metrics = ["total_cost", "imbalance", "qps", "recall_at_10"]
    labels = ["Total Cost", "Imbalance", "QPS", "Recall@10"]

    fixed = next(r for r in rows if r["mode"] == "fixed")
    adaptive = next(r for r in rows if r["mode"] == "adaptive")

    fixed_vals = [float(fixed[m]) for m in metrics]
    adapt_vals = [float(adaptive[m]) for m in metrics]

    x = list(range(len(metrics)))
    w = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar([i - w / 2 for i in x], fixed_vals, width=w, label="Fixed")
    plt.bar([i + w / 2 for i in x], adapt_vals, width=w, label="Adaptive")
    plt.xticks(x, labels, rotation=15)
    plt.title("Fixed vs Adaptive on Skew Workload")
    plt.tight_layout()
    plt.legend()
    plt.savefig(out_path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", default="outputs/harmony_skew")
    args = ap.parse_args()

    out_root = Path(args.output_root)
    plots_dir = out_root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    balanced_rows = read_csv(out_root / "balanced" / "plan_results.csv")
    skew_rows = read_csv(out_root / "skew" / "plan_results.csv")
    fixed_vs_adapt = read_csv(out_root / "fixed_vs_adaptive_skew.csv")

    fixed_plan = next(r for r in fixed_vs_adapt if r["mode"] == "fixed")["plan"]
    adapt_plan = next(r for r in fixed_vs_adapt if r["mode"] == "adaptive")["plan"]

    fixed_load = read_csv(out_root / "skew" / f"node_load_{fixed_plan}.csv")
    adapt_load = read_csv(out_root / "skew" / f"node_load_{adapt_plan}.csv")

    plot_cost_imbalance(balanced_rows, skew_rows, plots_dir / "cost_imbalance_by_plan.png")
    plot_node_load(fixed_load, adapt_load, plots_dir / "node_load_fixed_vs_adaptive.png", f"{fixed_plan} vs {adapt_plan}")
    plot_fixed_vs_adaptive(fixed_vs_adapt, plots_dir / "fixed_vs_adaptive_metrics.png")

    print(f"plots saved to {plots_dir}")


if __name__ == "__main__":
    main()
