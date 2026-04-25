#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_final_summary(initial: dict, fixed: dict, adaptive: dict, out_png: Path) -> None:
    labels = ["Initial", "Skew-Fixed", "Skew-Adaptive"]
    series = [initial, fixed, adaptive]

    total_cost = [float(s["total_cost"]) for s in series]
    total_comp = [float(s["total_comp"]) for s in series]
    total_comm = [float(s["total_comm"]) for s in series]
    imbalance = [float(s["imbalance"]) for s in series]
    qps = [float(s["qps"]) for s in series]
    recall = [float(s["recall_at_10"]) for s in series]

    x = list(range(len(labels)))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].bar(x, total_cost)
    axes[0, 0].set_title("Total Cost")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(labels, rotation=10)

    w = 0.25
    axes[0, 1].bar([i - w for i in x], total_comp, width=w, label="Comp")
    axes[0, 1].bar(x, total_comm, width=w, label="Comm")
    axes[0, 1].bar([i + w for i in x], imbalance, width=w, label="Imbalance")
    axes[0, 1].set_title("Cost Components")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(labels, rotation=10)
    axes[0, 1].legend()

    axes[1, 0].bar(x, qps)
    axes[1, 0].set_title("QPS")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels, rotation=10)

    axes[1, 1].bar(x, recall)
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].set_title("Recall@10")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels, rotation=10)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)


def plot_per_query_line(initial_rows: list[dict], fixed_rows: list[dict], adaptive_rows: list[dict], out_png: Path) -> None:
    def y(rows: list[dict], key: str) -> list[float]:
        return [float(r[key]) for r in rows]

    n = min(len(initial_rows), len(fixed_rows), len(adaptive_rows))
    x = list(range(n))

    init_cost = y(initial_rows[:n], "query_cost")
    fixed_cost = y(fixed_rows[:n], "query_cost")
    adapt_cost = y(adaptive_rows[:n], "query_cost")

    init_rec = y(initial_rows[:n], "recall_at_k")
    fixed_rec = y(fixed_rows[:n], "recall_at_k")
    adapt_rec = y(adaptive_rows[:n], "recall_at_k")

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    axes[0].plot(x, init_cost, label="Initial")
    axes[0].plot(x, fixed_cost, label="Skew-Fixed")
    axes[0].plot(x, adapt_cost, label="Skew-Adaptive")
    axes[0].set_title("Per-Query Cost")
    axes[0].set_xlabel("Query ID")
    axes[0].set_ylabel("Cost")
    axes[0].legend()

    axes[1].plot(x, init_rec, label="Initial")
    axes[1].plot(x, fixed_rec, label="Skew-Fixed")
    axes[1].plot(x, adapt_rec, label="Skew-Adaptive")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Per-Query Recall@K")
    axes[1].set_xlabel("Query ID")
    axes[1].set_ylabel("Recall")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial-dir", default="outputs/harmony_cpp")
    ap.add_argument("--skew-dir", default="outputs/harmony_skew/skew")
    ap.add_argument("--out-dir", default="outputs/harmony_skew/final_plots")
    args = ap.parse_args()

    initial_dir = Path(args.initial_dir)
    skew_dir = Path(args.skew_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    initial = read_json(initial_dir / "final_metrics.json")
    fixed = read_json(skew_dir / "final_metrics_fixed.json")
    adaptive = read_json(skew_dir / "final_metrics_adaptive.json")

    initial_rows = read_csv(initial_dir / "per_query_metrics_initial.csv")
    fixed_rows = read_csv(skew_dir / "per_query_metrics_fixed.csv")
    adaptive_rows = read_csv(skew_dir / "per_query_metrics_adaptive.csv")

    plot_final_summary(initial, fixed, adaptive, out_dir / "final_summary_bar.png")
    plot_per_query_line(initial_rows, fixed_rows, adaptive_rows, out_dir / "per_query_cost_recall_line.png")

    print(f"saved plots to {out_dir}")


if __name__ == "__main__":
    main()
