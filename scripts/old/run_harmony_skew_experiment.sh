#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/harmony_skew}"
NQ="${NQ:-200}"
TOPK="${TOPK:-10}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-6}"
ALPHA="${ALPHA:-1e-6}"
COMM_WEIGHT="${COMM_WEIGHT:-1.0}"
PREWARM_SIZE="${PREWARM_SIZE:-256}"
PLANS="${PLANS:-6x1 3x2 2x3 1x6}"
SKEW_RATIO="${SKEW_RATIO:-0.85}"
HOT_VEC_PART="${HOT_VEC_PART:--1}"
VEC_PARTS_REF="${VEC_PARTS_REF:-6}"
FIXED_PLAN="${FIXED_PLAN:-3x2}"

BIN_DIR="bin"
BIN_PATH="${BIN_DIR}/harmony_pipeline_cpp"
mkdir -p "${BIN_DIR}" "${OUTPUT_ROOT}"

echo "[1/7] BUILD C++ pipeline"
g++ -std=c++17 -O2 -pthread src/harmony_pipeline.cpp -o "${BIN_PATH}"

echo "[2/7] GENERATE balanced + skew workloads"
python3 scripts/create_skew_workload.py \
  --dataset-dir "${DATASET_DIR}" \
  --output-root "${OUTPUT_ROOT}" \
  --nq "${NQ}" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --vec-parts-ref "${VEC_PARTS_REF}" \
  --skew-ratio "${SKEW_RATIO}" \
  --hot-vec-part "${HOT_VEC_PART}"

echo "[3/7] EVALUATE balanced workload"
"${BIN_PATH}" evaluate \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_ROOT}/balanced" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --num-workers "${NUM_WORKERS}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}" \
  --plans ${PLANS}

"${BIN_PATH}" final \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_ROOT}/balanced" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}"

echo "[4/7] EVALUATE skew workload"
"${BIN_PATH}" evaluate \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_ROOT}/skew" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --num-workers "${NUM_WORKERS}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}" \
  --plans ${PLANS}

cp "${OUTPUT_ROOT}/skew/best_plan.json" "${OUTPUT_ROOT}/skew/best_plan_adaptive.json"

if [[ "${FIXED_PLAN}" == "balanced_best" ]]; then
  cp "${OUTPUT_ROOT}/balanced/best_plan.json" "${OUTPUT_ROOT}/skew/best_plan_fixed.json"
else
  python3 - << PY
import json
from pathlib import Path

fixed = "${FIXED_PLAN}".strip().lower()
if "x" not in fixed:
    raise ValueError("FIXED_PLAN must be like 3x2 or 'balanced_best'")
d, v = fixed.split("x", 1)
d = int(d); v = int(v)
if d <= 0 or v <= 0:
    raise ValueError("FIXED_PLAN dims/vec parts must be positive")

root = Path("${OUTPUT_ROOT}")
out = root / "skew" / "best_plan_fixed.json"
out.write_text(json.dumps({
    "plan": f"D{d}_V{v}",
    "dim_parts": d,
    "vec_parts": v
}, indent=2), encoding="utf-8")
print(f"wrote {out}")
PY
fi

echo "[5/7] FINAL on skew with fixed plan (${FIXED_PLAN})"
cp "${OUTPUT_ROOT}/skew/best_plan_fixed.json" "${OUTPUT_ROOT}/skew/best_plan.json"
"${BIN_PATH}" final \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_ROOT}/skew" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}"
cp "${OUTPUT_ROOT}/skew/final_metrics.json" "${OUTPUT_ROOT}/skew/final_metrics_fixed.json"

echo "[6/7] FINAL on skew with adaptive skew-best plan"
cp "${OUTPUT_ROOT}/skew/best_plan_adaptive.json" "${OUTPUT_ROOT}/skew/best_plan.json"
"${BIN_PATH}" final \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_ROOT}/skew" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}"
cp "${OUTPUT_ROOT}/skew/final_metrics.json" "${OUTPUT_ROOT}/skew/final_metrics_adaptive.json"

echo "[7/7] BUILD summary CSV + plots"
python3 - << PY
import csv, json
from pathlib import Path
root = Path("${OUTPUT_ROOT}")
fixed = json.loads((root / "skew" / "final_metrics_fixed.json").read_text())
adapt = json.loads((root / "skew" / "final_metrics_adaptive.json").read_text())
out = root / "fixed_vs_adaptive_skew.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["mode", "plan", "total_cost", "imbalance", "qps", "recall_at_10"])
    w.writerow(["fixed", fixed["plan"], fixed["total_cost"], fixed["imbalance"], fixed["qps"], fixed["recall_at_10"]])
    w.writerow(["adaptive", adapt["plan"], adapt["total_cost"], adapt["imbalance"], adapt["qps"], adapt["recall_at_10"]])
print(f"wrote {out}")
PY

MPLCONFIGDIR=/tmp/mpl python3 scripts/plot_skew_experiment.py --output-root "${OUTPUT_ROOT}"

echo "Done. Results in ${OUTPUT_ROOT}"
