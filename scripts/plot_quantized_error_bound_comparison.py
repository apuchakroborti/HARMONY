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
    for row in rows:
        row["nprobe"] = int(row["nprobe"])
        row["qps"] = float(row["qps"])
        row["recall_at_k"] = float(row["recall_at_k"])
    rows.sort(key=lambda row: row["nprobe"])
    return rows


def subset(rows: list[dict], workload: str) -> list[dict]:
    out = [row for row in rows if row["workload"] == workload]
    out.sort(key=lambda row: row["nprobe"])
    return out


def detect_error_bound(path: Path) -> str:
    rows = read_rows(path)
    if rows and str(rows[0].get("error_bound", "")).strip():
        return str(rows[0]["error_bound"])
    for part in path.parts:
        if part.startswith("eb_"):
            return part[3:].replace("p", ".")
    return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare quantized residual QPS-vs-recall curves across error bounds.")
    ap.add_argument(
        "--quantized-root",
        default="outputs/workflow/quantized_residual_final_evaluation",
    )
    ap.add_argument(
        "--pruning-tag",
        default="pruning_off",
        choices=["pruning_off", "pruning_on"],
    )
    ap.add_argument(
        "--out",
        default="outputs/workflow/quantized_residual_final_evaluation/plots/quantized_error_bound_comparison.png",
    )
    ap.add_argument(
        "--annotate-nprobe",
        action="store_true",
    )
    args = ap.parse_args()

    root = Path(args.quantized_root)
    eb_dirs = sorted(p for p in root.glob("eb_*") if p.is_dir())
    if not eb_dirs:
        raise SystemExit(f"no eb_* directories found in {root}")

    csvs: list[tuple[str, Path]] = []
    for eb_dir in eb_dirs:
        csv_path = eb_dir / args.pruning_tag / f"quantized_final_eval_results_{args.pruning_tag}.csv"
        if csv_path.is_file():
            csvs.append((detect_error_bound(csv_path), csv_path))
    if not csvs:
        raise SystemExit(f"no quantized result csvs found for pruning tag {args.pruning_tag}")

    colors = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2"]
    marker_map = {"balanced": "o", "skew": "^"}

    topk_values: set[int] = set()
    plt.figure(figsize=(18, 10))
    ax = plt.gca()
    for idx, (eb, csv_path) in enumerate(csvs):
        color = colors[idx % len(colors)]
        eb_rows = read_rows(csv_path)
        for workload in ("balanced", "skew"):
            rows = subset(eb_rows, workload)
            if not rows:
                continue
            recall = [row["recall_at_k"] for row in rows]
            qps = [row["qps"] for row in rows]
            nprobe = [row["nprobe"] for row in rows]
            topk_values.update(int(row["topk"]) for row in rows if str(row.get("topk", "")).strip())
            ax.plot(
                recall,
                qps,
                label=f"eb={eb} | {workload}",
                color=color,
                marker=marker_map[workload],
                markerfacecolor=color if workload == "balanced" else "white",
                markeredgewidth=2,
                linewidth=2.5,
                markersize=9,
            )
            if args.annotate_nprobe:
                for x, y, n in zip(recall, qps, nprobe):
                    ax.annotate(
                        f"n={n}",
                        (x, y),
                        textcoords="offset points",
                        xytext=(4, 4),
                        fontsize=8,
                        color=color,
                    )

    if len(topk_values) == 1:
        recall_label = f"Recall@{next(iter(topk_values))}"
    else:
        recall_label = "Recall@K"

    ax.set_title(f"Quantized Residual Comparison Across Error Bounds ({args.pruning_tag})", fontsize=22)
    ax.set_xlabel(recall_label, fontsize=16)
    ax.set_ylabel("QPS", fontsize=16)
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(alpha=0.3)

    main_legend = ax.legend(
        loc="center left",
        bbox_to_anchor=(0.54, 0.5),
        fontsize=16,
        frameon=True,
    )
    ax.add_artist(main_legend)

    from matplotlib.lines import Line2D
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", linewidth=2, markersize=9, label="balanced"),
        Line2D([0], [0], color="black", linestyle="-", marker="^", linewidth=2, markersize=9,
               markerfacecolor="white", markeredgewidth=2, label="skew"),
    ]
    ax.legend(
        handles=style_handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        fontsize=16,
        frameon=True,
    )

    plt.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.11)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=180)
    print(f"saved quantized error-bound comparison plot: {out}")


if __name__ == "__main__":
    main()
