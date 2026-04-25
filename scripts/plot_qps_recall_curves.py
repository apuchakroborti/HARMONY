#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["nprobe"]))
    return rows


def to_float(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot QPS vs Recall curves for balanced and skew workloads")
    ap.add_argument("--balanced-csv", required=True)
    ap.add_argument("--skew-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    balanced_csv = Path(args.balanced_csv)
    skew_csv = Path(args.skew_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    b = read_rows(balanced_csv)
    s = read_rows(skew_csv)

    b_qps = to_float(b, "qps")
    b_rec = to_float(b, "recall_at_k")
    b_np = [int(r["nprobe"]) for r in b]

    s_qps = to_float(s, "qps")
    s_rec = to_float(s, "recall_at_k")
    s_np = [int(r["nprobe"]) for r in s]

    # Balanced plot
    plt.figure(figsize=(8, 6))
    plt.plot(b_qps, b_rec, marker="o")
    for x, y, n in zip(b_qps, b_rec, b_np):
        plt.annotate(f"nprobe={n}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    plt.xlabel("QPS")
    plt.ylabel("Recall@K")
    plt.title("Balanced Workload: QPS vs Recall")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "balanced_qps_vs_recall.png", dpi=160)

    # Skew plot
    plt.figure(figsize=(8, 6))
    plt.plot(s_qps, s_rec, marker="o", color="tab:orange")
    for x, y, n in zip(s_qps, s_rec, s_np):
        plt.annotate(f"nprobe={n}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    plt.xlabel("QPS")
    plt.ylabel("Recall@K")
    plt.title("Skewed Workload (TopK=100): QPS vs Recall")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "skew_qps_vs_recall_topk100.png", dpi=160)

    # Combined two-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(b_qps, b_rec, marker="o")
    axes[0].set_title("Balanced")
    axes[0].set_xlabel("QPS")
    axes[0].set_ylabel("Recall@K")
    axes[0].grid(alpha=0.3)

    axes[1].plot(s_qps, s_rec, marker="o", color="tab:orange")
    axes[1].set_title("Skewed (TopK=100)")
    axes[1].set_xlabel("QPS")
    axes[1].set_ylabel("Recall@K")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "qps_vs_recall_combined.png", dpi=160)

    print(f"saved plots to {out_dir}")


if __name__ == "__main__":
    main()
