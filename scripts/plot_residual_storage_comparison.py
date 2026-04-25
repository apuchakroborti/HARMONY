#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_one_row(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"no rows found in {path}")
    row = rows[0]
    for key in [
        "original_fp_bytes",
        "centroid_vector_bytes",
        "residual_value_bytes",
        "centroid_id_bytes",
        "original_total_bytes",
        "residual_total_bytes",
        "original_bits_per_dim",
        "residual_bits_per_dim",
        "residual_storage_ratio",
    ]:
        row[key] = float(row[key])
    return row


def bytes_to_mib(x: float) -> float:
    return x / (1024.0 * 1024.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot storage comparison for residual-exact evaluation")
    ap.add_argument("--results-csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    row = read_one_row(Path(args.results_csv))

    original = row["original_fp_bytes"]
    centroid = row["centroid_vector_bytes"]
    residual_value = row["residual_value_bytes"]
    label_bytes = row["centroid_id_bytes"]
    original_total = row["original_total_bytes"]
    residual_total = row["residual_total_bytes"]
    original_bits = int(row["original_bits_per_dim"])
    residual_bits = int(row["residual_bits_per_dim"])
    ratio = row["residual_storage_ratio"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    total_labels = ["Full Precision", "Residual Only"]
    total_sizes = [bytes_to_mib(original_total), bytes_to_mib(residual_total)]
    total_bars = axes[0].bar(total_labels, total_sizes, color=["#355C7D", "#6C9A8B"])
    axes[0].set_ylabel("Storage (MiB)")
    axes[0].set_title(f"Total Storage ({original_bits}-bit vs {residual_bits}-bit)")
    axes[0].grid(axis="y", alpha=0.25)
    for bar, size in zip(total_bars, total_sizes):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{size:.2f} MiB",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    comp_labels = ["Base Vectors", "Residual Values", "Centroids", "Cluster Labels"]
    comp_sizes = [
        bytes_to_mib(original),
        bytes_to_mib(residual_value),
        bytes_to_mib(centroid),
        bytes_to_mib(label_bytes),
    ]
    comp_colors = ["#355C7D", "#6C9A8B", "#F8B195", "#C06C84"]
    comp_bars = axes[1].bar(comp_labels, comp_sizes, color=comp_colors)
    axes[1].set_ylabel("Storage (MiB)")
    axes[1].set_title(f"Component Sizes (residual ratio={ratio:.3f})")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].tick_params(axis="x", rotation=15)
    for bar, size in zip(comp_bars, comp_sizes):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{size:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print(f"saved storage plot: {out}")


if __name__ == "__main__":
    main()
