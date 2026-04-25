#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        row["nprobe"] = int(row["nprobe"])
        row["total_cost"] = float(row["total_cost"])
        row["imbalance"] = float(row["imbalance"])

    rows.sort(key=lambda row: row["nprobe"])
    return rows


def subset(rows: list[dict], workload: str) -> list[dict]:
    out = [row for row in rows if row["workload"] == workload]
    out.sort(key=lambda row: row["nprobe"])
    return out


def detect_error_bound_label(path: Path) -> str:
    rows = read_rows(path)
    if rows and str(rows[0].get("error_bound", "")).strip():
        return f"Quantized eb={rows[0]['error_bound']}"
    for part in path.parts:
        if part.startswith("eb_"):
            return f"Quantized eb={part[3:].replace('p', '.')}"
    return "Quantized"


def build_quantized_sources(root: Path, preferred_eb: str | None) -> list[tuple[str, str, str, Path]]:
    eb_dirs = sorted(p for p in root.glob("eb_*") if p.is_dir())
    sources: list[tuple[str, str, str, Path]] = []
    if eb_dirs:
        if preferred_eb is not None:
            preferred_tag = f"eb_{preferred_eb.replace('.', 'p')}"
            eb_dirs = [p for p in eb_dirs if p.name == preferred_tag]
        for eb_dir in eb_dirs:
            for pruning_tag in ("pruning_off", "pruning_on"):
                csv_path = eb_dir / pruning_tag / f"quantized_final_eval_results_{pruning_tag}.csv"
                if not csv_path.is_file():
                    continue
                condition = detect_error_bound_label(csv_path)
                sources.extend([
                    (condition, pruning_tag, "balanced", csv_path),
                    (condition, pruning_tag, "skew", csv_path),
                ])
        return sources

    legacy_off = root / "pruning_off" / "quantized_final_eval_results_pruning_off.csv"
    legacy_on = root / "pruning_on" / "quantized_final_eval_results_pruning_on.csv"
    if legacy_off.is_file():
        label = detect_error_bound_label(legacy_off)
        sources.extend([
            (label, "pruning_off", "balanced", legacy_off),
            (label, "pruning_off", "skew", legacy_off),
        ])
    if legacy_on.is_file():
        label = detect_error_bound_label(legacy_on)
        sources.extend([
            (label, "pruning_on", "balanced", legacy_on),
            (label, "pruning_on", "skew", legacy_on),
        ])
    return sources


def add_metric_line(
    ax: plt.Axes,
    rows: list[dict],
    metric_key: str,
    label: str,
    color: str,
    linestyle: str,
    marker: str,
    marker_face_color: str,
    annotate_nprobe: bool,
) -> None:
    nprobe = [row["nprobe"] for row in rows]
    metric = [row[metric_key] for row in rows]

    ax.plot(
        nprobe,
        metric,
        label=label,
        color=color,
        linestyle=linestyle,
        marker=marker,
        markerfacecolor=marker_face_color,
        markeredgewidth=2,
        linewidth=2,
        markersize=9,
        alpha=0.95,
    )

    if annotate_nprobe:
        for x, y in zip(nprobe, metric):
            ax.annotate(
                f"n={x}",
                (x, y),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
                color=color,
            )


def annotate_equal_series(
    ax: plt.Axes,
    series_map: dict[tuple[str, str, str], list[dict]],
    metric_key: str,
) -> None:
    residual_keys = [key for key in series_map if key[0] == "Residual"]
    quantized_keys = [key for key in series_map if key[0].startswith("Quantized")]
    for rkey in residual_keys:
        _, pruning_tag, workload = rkey
        for qkey in quantized_keys:
            _, q_pruning_tag, q_workload = qkey
            if pruning_tag != q_pruning_tag or workload != q_workload:
                continue
            residual_rows = series_map[rkey]
            quantized_rows = series_map[qkey]
            if len(residual_rows) != len(quantized_rows):
                continue
            same = True
            for ra, rb in zip(residual_rows, quantized_rows):
                if ra["nprobe"] != rb["nprobe"] or abs(ra[metric_key] - rb[metric_key]) > 1e-9:
                    same = False
                    break
            if not same or not residual_rows:
                continue

            x = residual_rows[-1]["nprobe"]
            y = residual_rows[-1][metric_key]
            quantized_label = qkey[0]
            ax.annotate(
                f"Residual = {quantized_label}",
                (x, y),
                textcoords="offset points",
                xytext=(-150, -10 if workload == "balanced" else 10),
                fontsize=11,
                color="#444444",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#999999", "alpha": 0.9},
            )


def add_style_legend(ax: plt.Axes, color_map: dict[str, str], condition_names: list[str]) -> None:
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", linewidth=2, markersize=9, label="balanced"),
        Line2D(
            [0], [0], color="black", linestyle="-", marker="^", linewidth=2, markersize=9,
            markerfacecolor="white", markeredgewidth=2, label="skew"
        ),
        Line2D([0], [0], color="black", linestyle="-", linewidth=2, label="w/o pruning"),
        Line2D([0], [0], color="black", linestyle="--", linewidth=2, label="w/ pruning"),
    ]
    for condition in condition_names:
        style_handles.append(
            Line2D([0], [0], color=color_map[condition], linestyle="-", linewidth=2, label=condition)
        )
    style_legend = ax.legend(
        handles=style_handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        fontsize=20,
        frameon=True,
    )


def plot_metric(
    sources: list[tuple[str, str, str, Path]],
    metric_key: str,
    ylabel: str,
    title: str,
    out_path: Path,
    annotate_nprobe: bool,
) -> None:
    base_color_map = {
        "Base": "#1f77b4",
        "Residual": "#2ca02c",
    }
    quantized_palette = ["#d62728", "#ff7f0e", "#8c564b", "#e377c2", "#9467bd"]
    condition_names = []
    for condition, _, _, _ in sources:
        if condition not in condition_names:
            condition_names.append(condition)
    color_map: dict[str, str] = {}
    quantized_idx = 0
    for condition in condition_names:
        if condition in base_color_map:
            color_map[condition] = base_color_map[condition]
        else:
            color_map[condition] = quantized_palette[quantized_idx % len(quantized_palette)]
            quantized_idx += 1
    linestyle_map = {
        "pruning_off": "-",
        "pruning_on": "--",
    }
    marker_map = {
        "balanced": "o",
        "skew": "^",
    }
    plt.figure(figsize=(18, 10))
    ax = plt.gca()
    series_map: dict[tuple[str, str, str], list[dict]] = {}

    for condition, pruning_tag, workload, path in sources:
        rows = read_rows(path)
        workload_rows = subset(rows, workload)
        if not workload_rows:
            raise SystemExit(f"{path} does not contain workload='{workload}'")
        series_map[(condition, pruning_tag, workload)] = workload_rows

        label = f"{condition} | {'w/o pruning' if pruning_tag == 'pruning_off' else 'w/ pruning'} | {workload}"
        add_metric_line(
            ax=ax,
            rows=workload_rows,
            metric_key=metric_key,
            label=label,
            color=color_map[condition],
            linestyle=linestyle_map[pruning_tag],
            marker=marker_map[workload],
            marker_face_color=color_map[condition] if workload == "balanced" else "white",
            annotate_nprobe=annotate_nprobe,
        )

    annotate_equal_series(ax, series_map, metric_key)

    main_legend = ax.legend(
        loc="center left",
        bbox_to_anchor=(0.54, 0.5),
        fontsize=20,
        frameon=True,
    )
    ax.add_artist(main_legend)
    add_style_legend(ax, color_map, condition_names)

    ax.set_xlabel("nprobe")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=22)
    ax.grid(alpha=0.3)

    plt.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    print(f"saved merged plot: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Merge total-cost and imbalance vs nprobe plots across base, residual, and quantized outputs."
    )
    ap.add_argument(
        "--base-pruning-off",
        default="outputs/workflow/final_evaluation/pruning_off/final_eval_results_pruning_off.csv",
    )
    ap.add_argument(
        "--base-pruning-on",
        default="outputs/workflow/final_evaluation/pruning_on/final_eval_results_pruning_on.csv",
    )
    ap.add_argument(
        "--residual-pruning-off",
        default="outputs/workflow/residual_exact_final_evaluation/pruning_off/residual_final_eval_results_pruning_off.csv",
    )
    ap.add_argument(
        "--residual-pruning-on",
        default="outputs/workflow/residual_exact_final_evaluation/pruning_on/residual_final_eval_results_pruning_on.csv",
    )
    ap.add_argument(
        "--quantized-root",
        default="outputs/workflow/quantized_residual_final_evaluation",
    )
    ap.add_argument(
        "--quantized-eb",
        default="0.001",
        help="Only include this quantized error bound in the merged multi-method plots. Set empty string to include all.",
    )
    ap.add_argument(
        "--out-dir",
        default="outputs/workflow/final_evaluation/plots",
    )
    ap.add_argument(
        "--annotate-nprobe",
        action="store_true",
        help="Annotate each point with its nprobe value.",
    )
    args = ap.parse_args()

    sources = [
        ("Base", "pruning_off", "balanced", Path(args.base_pruning_off)),
        ("Base", "pruning_off", "skew", Path(args.base_pruning_off)),
        ("Base", "pruning_on", "balanced", Path(args.base_pruning_on)),
        ("Base", "pruning_on", "skew", Path(args.base_pruning_on)),
        ("Residual", "pruning_off", "balanced", Path(args.residual_pruning_off)),
        ("Residual", "pruning_off", "skew", Path(args.residual_pruning_off)),
        ("Residual", "pruning_on", "balanced", Path(args.residual_pruning_on)),
        ("Residual", "pruning_on", "skew", Path(args.residual_pruning_on)),
    ]
    preferred_eb = args.quantized_eb.strip() if args.quantized_eb is not None else ""
    sources.extend(build_quantized_sources(Path(args.quantized_root), preferred_eb or None))

    missing = [str(path) for _, _, _, path in sources if not path.is_file()]
    if missing:
        raise SystemExit("missing input csv(s):\n" + "\n".join(missing))

    out_dir = Path(args.out_dir)
    plot_metric(
        sources=sources,
        metric_key="total_cost",
        ylabel="total_cost",
        title="Total Cost vs nprobe: Base, Residual, and Quantized Across Workload and Pruning",
        out_path=out_dir / "merged_total_cost_vs_nprobe_all_conditions.png",
        annotate_nprobe=args.annotate_nprobe,
    )
    plot_metric(
        sources=sources,
        metric_key="imbalance",
        ylabel="imbalance",
        title="Imbalance vs nprobe: Base, Residual, and Quantized Across Workload and Pruning",
        out_path=out_dir / "merged_imbalance_vs_nprobe_all_conditions.png",
        annotate_nprobe=args.annotate_nprobe,
    )


if __name__ == "__main__":
    main()
