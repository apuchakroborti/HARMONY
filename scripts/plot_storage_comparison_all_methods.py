#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_one_row(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"no rows found in {path}")
    return rows[0]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def get_float(row: dict[str, str], key: str, fallback: dict | None = None) -> float:
    value = row.get(key)
    if value not in (None, ""):
        return float(value)
    if fallback is not None and key in fallback:
        return float(fallback[key])
    raise KeyError(key)


def human_bytes(value: float) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(value)
    unit = units[0]
    for next_unit in units[1:]:
        if size < 1024.0:
            break
        size /= 1024.0
        unit = next_unit
    return f"{size:.2f} {unit}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare storage across base, residual-exact, and quantized pipelines.")
    ap.add_argument(
        "--dataset-dir",
        default="/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k",
    )
    ap.add_argument(
        "--residual-results-csv",
        default="outputs/workflow/residual_exact_final_evaluation/pruning_off/residual_final_eval_results_pruning_off.csv",
    )
    ap.add_argument(
        "--quantized-results-csv",
        default="outputs/workflow/quantized_residual_final_evaluation/pruning_off/quantized_final_eval_results_pruning_off.csv",
    )
    ap.add_argument(
        "--out",
        default="outputs/workflow/final_evaluation/plots/storage_comparison_all_methods.png",
    )
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    base_file = dataset_dir / "cifar60k_base.fvecs"
    centroid_file = dataset_dir / "cifar60k_centroid_128.fvecs"
    cluster_label_file = dataset_dir / "cifar60k_cluster_id_128.ivecs"
    for req in (base_file, centroid_file, cluster_label_file):
        if not req.is_file():
            raise SystemExit(f"missing required file: {req}")

    residual = read_one_row(Path(args.residual_results_csv))
    quantized = read_one_row(Path(args.quantized_results_csv))
    residual_manifest: dict | None = None
    quantized_manifest: dict | None = None

    residual_run_dir = residual.get("run_dir")
    if residual_run_dir:
        residual_manifest_path = Path(residual_run_dir).parents[2] / "storage" / "residual_exact" / "storage_manifest.json"
        if residual_manifest_path.is_file():
            residual_manifest = read_json(residual_manifest_path)

    quantized_run_dir = quantized.get("run_dir")
    if quantized_run_dir:
        quantized_manifest_path = Path(quantized_run_dir).parents[2] / "storage" / "quantized_residual" / "storage_manifest.json"
        if quantized_manifest_path.is_file():
            quantized_manifest = read_json(quantized_manifest_path)

    bars = [
        {
            "label": "Full Precision",
            "main_name": "Base vectors",
            "main_bytes": float(base_file.stat().st_size),
            "centroid_bytes": float(centroid_file.stat().st_size),
            "label_bytes": float(cluster_label_file.stat().st_size),
        },
        {
            "label": "Residual Exact",
            "main_name": "Residual fp16",
            "main_bytes": get_float(residual, "residual_value_bytes", residual_manifest),
            "centroid_bytes": get_float(residual, "centroid_vector_bytes", residual_manifest),
            "label_bytes": get_float(residual, "centroid_id_bytes", residual_manifest),
        },
        {
            "label": "Quantized Residual",
            "main_name": "Residual int8",
            "main_bytes": get_float(quantized, "quantized_value_bytes", quantized_manifest),
            "centroid_bytes": get_float(quantized, "centroid_vector_bytes", quantized_manifest),
            "label_bytes": get_float(quantized, "centroid_id_bytes", quantized_manifest),
        },
    ]

    x = list(range(len(bars)))
    width = 0.62
    main_sizes = [bar["main_bytes"] for bar in bars]
    centroid_sizes = [bar["centroid_bytes"] for bar in bars]
    label_sizes = [bar["label_bytes"] for bar in bars]
    totals = [a + b + c for a, b, c in zip(main_sizes, centroid_sizes, label_sizes)]

    plt.figure(figsize=(14, 9))
    ax = plt.gca()

    main_bars = ax.bar(x, main_sizes, width=width, color="#355C7D", label="Primary data file")
    centroid_bars = ax.bar(x, centroid_sizes, width=width, bottom=main_sizes, color="#F8B195", label="Centroids")
    label_bars = ax.bar(
        x,
        label_sizes,
        width=width,
        bottom=[a + b for a, b in zip(main_sizes, centroid_sizes)],
        color="#6C9A8B",
        label="Cluster labels",
    )

    ax.set_xticks(x, [bar["label"] for bar in bars], fontsize=14)
    ax.set_ylabel("Storage (bytes)", fontsize=16)
    ax.set_title("Storage Comparison Across Full Precision, Residual, and Quantized Methods", fontsize=18)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=13)

    for idx, (main_bar, centroid_bar, label_bar, total, spec) in enumerate(zip(main_bars, centroid_bars, label_bars, totals, bars)):
        main_height = main_bar.get_height()
        if main_height > 0:
            ax.text(
                main_bar.get_x() + main_bar.get_width() / 2.0,
                main_height / 2.0,
                f"{spec['main_name']}\n{human_bytes(main_height)}",
                ha="center",
                va="center",
                fontsize=10,
                color="white",
                fontweight="bold",
            )
        ax.text(
            main_bar.get_x() + main_bar.get_width() / 2.0,
            total,
            human_bytes(total),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

        x_center = main_bar.get_x() + main_bar.get_width() / 2.0
        centroid_y = main_sizes[idx] + centroid_sizes[idx] / 2.0
        label_y = main_sizes[idx] + centroid_sizes[idx] + label_sizes[idx] / 2.0

        ax.annotate(
            f"Centroids: {human_bytes(centroid_sizes[idx])}",
            (x_center, centroid_y),
            textcoords="offset points",
            xytext=(-115, 0),
            ha="right",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#F8B195", "alpha": 0.95},
            arrowprops={"arrowstyle": "-", "color": "#F8B195", "lw": 1.5},
        )
        ax.annotate(
            f"Cluster labels: {human_bytes(label_sizes[idx])}",
            (x_center, label_y),
            textcoords="offset points",
            xytext=(115, 0),
            ha="left",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#6C9A8B", "alpha": 0.95},
            arrowprops={"arrowstyle": "-", "color": "#6C9A8B", "lw": 1.5},
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    print(f"saved storage comparison plot: {out}")


if __name__ == "__main__":
    main()
