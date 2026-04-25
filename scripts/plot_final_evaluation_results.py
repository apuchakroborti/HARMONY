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
    for r in rows:
        r["nprobe"] = int(r["nprobe"])
        for k in ["qps", "recall_at_k", "total_cost", "imbalance", "overall_node_throughput"]:
            if k in r and str(r[k]).strip() != "":
                r[k] = float(r[k])
            else:
                r[k] = 0.0
    return rows


def subset(rows: list[dict], workload: str) -> list[dict]:
    out = [r for r in rows if r["workload"] == workload]
    out.sort(key=lambda x: x["nprobe"])
    return out


def plot_qps_recall(
    rows: list[dict],
    title: str,
    out_path: Path,
    label: str | None = None,
    label_offset: tuple[int, int] = (6, 6),
) -> None:
    qps = [r["qps"] for r in rows]
    rec = [r["recall_at_k"] for r in rows]
    npv = [r["nprobe"] for r in rows]
    topk_vals = sorted({int(r["topk"]) for r in rows if str(r.get("topk", "")).strip() != ""})
    recall_label = f"Recall@{topk_vals[0]}" if len(topk_vals) == 1 else "Recall@K"

    plt.figure(figsize=(8, 6))
    (line,) = plt.plot(rec, qps, marker="o", linewidth=2, label=label)
    line_color = line.get_color()
    for x, y, n in zip(rec, qps, npv):
        plt.annotate(
            f"n={n}\n({x:.3f}, {y:.1f})",
            (x, y),
            textcoords="offset points",
            xytext=label_offset,
            fontsize=7,
            color=line_color,
        )
    plt.xlabel(recall_label)
    plt.ylabel("QPS")
    plt.title(title)
    plt.grid(alpha=0.3)
    if label:
        plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=170)


def plot_qps_recall_compare(
    rows_a: list[dict],
    rows_b: list[dict],
    title: str,
    out_path: Path,
    label_a: str,
    label_b: str,
) -> None:
    topk_vals = sorted(
        {int(r["topk"]) for r in rows_a + rows_b if str(r.get("topk", "")).strip() != ""}
    )
    recall_label = f"Recall@{topk_vals[0]}" if len(topk_vals) == 1 else "Recall@K"

    is_skew_plot = "skew" in title.lower()

    plt.figure(figsize=(8, 6))
    for rows, label, label_offset in (
        (rows_a, label_a, (6, 8)),
        (rows_b, label_b, (6, -22)),
    ):
        qps = [r["qps"] for r in rows]
        rec = [r["recall_at_k"] for r in rows]
        npv = [r["nprobe"] for r in rows]
        (line,) = plt.plot(rec, qps, marker="o", linewidth=2, label=label)
        line_color = line.get_color()
        for x, y, n in zip(rec, qps, npv):
            point_offset = label_offset
            if is_skew_plot and n == 8:
                point_offset = (6, 8)
            plt.annotate(
                f"n={n}\n({x:.3f}, {y:.1f})",
                (x, y),
                textcoords="offset points",
                xytext=point_offset,
                fontsize=7,
                color=line_color,
            )

    plt.xlabel(recall_label)
    plt.ylabel("QPS")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=170)


def plot_cost_imbalance(rows_b: list[dict], rows_s: list[dict], out_path: Path) -> None:
    n_b = [r["nprobe"] for r in rows_b]
    c_b = [r["total_cost"] for r in rows_b]
    i_b = [r["imbalance"] for r in rows_b]

    n_s = [r["nprobe"] for r in rows_s]
    c_s = [r["total_cost"] for r in rows_s]
    i_s = [r["imbalance"] for r in rows_s]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(n_b, c_b, marker="o", linewidth=2, label="balanced")
    axes[0].plot(n_s, c_s, marker="o", linewidth=2, label="skew")
    axes[0].set_xlabel("nprobe")
    axes[0].set_ylabel("total_cost")
    axes[0].set_title("Total Cost vs nprobe")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(n_b, i_b, marker="o", linewidth=2, label="balanced")
    axes[1].plot(n_s, i_s, marker="o", linewidth=2, label="skew")
    axes[1].set_xlabel("nprobe")
    axes[1].set_ylabel("imbalance")
    axes[1].set_title("Imbalance vs nprobe")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-csv", required=True)
    ap.add_argument("--compare-results-csv")
    ap.add_argument("--base-label", default="w/o pruning")
    ap.add_argument("--compare-label", default="w/ pruning")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rows = read_rows(Path(args.results_csv))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    b = subset(rows, "balanced")
    s = subset(rows, "skew")
    if not b or not s:
        raise SystemExit("results csv must contain both workloads: balanced and skew")

    if args.compare_results_csv:
        compare_rows = read_rows(Path(args.compare_results_csv))
        b_cmp = subset(compare_rows, "balanced")
        s_cmp = subset(compare_rows, "skew")
        if not b_cmp or not s_cmp:
            raise SystemExit("compare results csv must contain both workloads: balanced and skew")
        plot_qps_recall_compare(
            b, b_cmp,
            "Balanced Workload: QPS vs Recall",
            out_dir / "balanced_qps_vs_recall_compare.png",
            args.base_label,
            args.compare_label,
        )
        plot_qps_recall_compare(
            s, s_cmp,
            "Skew Workload: QPS vs Recall",
            out_dir / "skew_qps_vs_recall_compare.png",
            args.base_label,
            args.compare_label,
        )
    else:
        plot_qps_recall(b, "Balanced Workload: QPS vs Recall", out_dir / "balanced_qps_vs_recall_line.png")
        plot_qps_recall(s, "Skew Workload: QPS vs Recall", out_dir / "skew_qps_vs_recall_line.png")

    plot_cost_imbalance(b, s, out_dir / "cost_imbalance_vs_nprobe.png")

    print(f"saved plots in {out_dir}")


if __name__ == "__main__":
    main()
