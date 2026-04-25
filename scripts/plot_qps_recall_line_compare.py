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


def parse_input_spec(spec: str) -> list[tuple[str, Path]]:
    # format: "label1:path1,label2:path2"
    out: list[tuple[str, Path]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"invalid input item '{item}', expected label:path")
        label, path = item.split(":", 1)
        out.append((label.strip(), Path(path.strip())))
    if not out:
        raise ValueError("no valid inputs")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare QPS vs Recall@K lines from one/multiple CSV files")
    ap.add_argument("--inputs", required=True, help="label:path,label:path,...")
    ap.add_argument("--title", default="QPS vs Recall@K")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    inputs = parse_input_spec(args.inputs)

    plt.figure(figsize=(9, 6))
    for label, csv_path in inputs:
        rows = read_rows(csv_path)
        qps = [float(r["qps"]) for r in rows]
        rec = [float(r["recall_at_k"]) for r in rows]
        npv = [int(r["nprobe"]) for r in rows]
        plt.plot(qps, rec, marker="o", linewidth=2, label=label)
        for x, y, n in zip(qps, rec, npv):
            plt.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)

    plt.xlabel("QPS")
    plt.ylabel("Recall@K")
    plt.title(args.title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=170)
    print(f"saved line plot: {out}")


if __name__ == "__main__":
    main()
