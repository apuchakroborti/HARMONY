#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
OUTPUT_INITIAL="${OUTPUT_INITIAL:-outputs/harmony_cpp}"
OUTPUT_SKEW_ROOT="${OUTPUT_SKEW_ROOT:-outputs/harmony_skew}"
TOPK="${TOPK:-10}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-6}"
# Keep final execution consistent with evaluate alpha default.
ALPHA="${ALPHA:-1e-5}"
COMM_WEIGHT="${COMM_WEIGHT:-1.0}"
PREWARM_SIZE="${PREWARM_SIZE:-256}"
NPROBE="${NPROBE:-${NUM_WORKERS}}"
ENABLE_PRUNING="${ENABLE_PRUNING:-0}"
# FIXED_PLAN="${FIXED_PLAN:-3x2}"
FIXED_PLAN="${FIXED_PLAN:-2x4}"

BIN_DIR="${BIN_DIR:-bin}"
BIN_PATH="${BIN_DIR}/harmony_pipeline_cpp"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${BIN_DIR}" "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/initial_and_skey_query_executing_topk${TOPK}_seed${SEED}_fixed${FIXED_PLAN}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[initial_and_skey_query_executing] log: ${LOG_FILE}"
if [[ ! -x "${BIN_PATH}" ]]; then
  echo "binary not found; building ${BIN_PATH}"
  g++ -std=c++17 -O2 -pthread src/harmony_pipeline.cpp -o "${BIN_PATH}"
fi

echo "[1/5] final execute on initial workload"
"${BIN_PATH}" final \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_INITIAL}" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}" \
  --nprobe "${NPROBE}" \
  $([[ "${ENABLE_PRUNING}" == "1" ]] && echo "--enable-pruning")
cp "${OUTPUT_INITIAL}/per_query_metrics_final.csv" "${OUTPUT_INITIAL}/per_query_metrics_initial.csv"
cp "${OUTPUT_INITIAL}/node_throughput_final.csv" "${OUTPUT_INITIAL}/node_throughput_initial.csv"
echo "initial per-query metrics:"
cat "${OUTPUT_INITIAL}/per_query_metrics_initial.csv"
echo "initial node throughput:"
cat "${OUTPUT_INITIAL}/node_throughput_initial.csv"

echo "[2/5] create fixed/adaptive plan files for skew"
cp "${OUTPUT_SKEW_ROOT}/skew/best_plan.json" "${OUTPUT_SKEW_ROOT}/skew/best_plan_adaptive.json"
if [[ "${FIXED_PLAN}" == "balanced_best" ]]; then
  cp "${OUTPUT_SKEW_ROOT}/balanced/best_plan.json" "${OUTPUT_SKEW_ROOT}/skew/best_plan_fixed.json"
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
out = Path("${OUTPUT_SKEW_ROOT}") / "skew" / "best_plan_fixed.json"
out.write_text(json.dumps({"plan": f"D{d}_V{v}", "dim_parts": d, "vec_parts": v}, indent=2), encoding="utf-8")
print(f"wrote {out}")
PY
fi

echo "[3/5] final execute on skew with fixed plan (${FIXED_PLAN})"
cp "${OUTPUT_SKEW_ROOT}/skew/best_plan_fixed.json" "${OUTPUT_SKEW_ROOT}/skew/best_plan.json"
"${BIN_PATH}" final \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_SKEW_ROOT}/skew" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}" \
  --nprobe "${NPROBE}" \
  $([[ "${ENABLE_PRUNING}" == "1" ]] && echo "--enable-pruning")
cp "${OUTPUT_SKEW_ROOT}/skew/final_metrics.json" "${OUTPUT_SKEW_ROOT}/skew/final_metrics_fixed.json"
cp "${OUTPUT_SKEW_ROOT}/skew/per_query_metrics_final.csv" "${OUTPUT_SKEW_ROOT}/skew/per_query_metrics_fixed.csv"
cp "${OUTPUT_SKEW_ROOT}/skew/node_throughput_final.csv" "${OUTPUT_SKEW_ROOT}/skew/node_throughput_fixed.csv"
echo "skew-fixed per-query metrics:"
cat "${OUTPUT_SKEW_ROOT}/skew/per_query_metrics_fixed.csv"
echo "skew-fixed node throughput:"
cat "${OUTPUT_SKEW_ROOT}/skew/node_throughput_fixed.csv"

echo "[4/5] final execute on skew with adaptive plan"
cp "${OUTPUT_SKEW_ROOT}/skew/best_plan_adaptive.json" "${OUTPUT_SKEW_ROOT}/skew/best_plan.json"
"${BIN_PATH}" final \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_SKEW_ROOT}/skew" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}" \
  --nprobe "${NPROBE}" \
  $([[ "${ENABLE_PRUNING}" == "1" ]] && echo "--enable-pruning")
cp "${OUTPUT_SKEW_ROOT}/skew/final_metrics.json" "${OUTPUT_SKEW_ROOT}/skew/final_metrics_adaptive.json"
cp "${OUTPUT_SKEW_ROOT}/skew/per_query_metrics_final.csv" "${OUTPUT_SKEW_ROOT}/skew/per_query_metrics_adaptive.csv"
cp "${OUTPUT_SKEW_ROOT}/skew/node_throughput_final.csv" "${OUTPUT_SKEW_ROOT}/skew/node_throughput_adaptive.csv"
echo "skew-adaptive per-query metrics:"
cat "${OUTPUT_SKEW_ROOT}/skew/per_query_metrics_adaptive.csv"
echo "skew-adaptive node throughput:"
cat "${OUTPUT_SKEW_ROOT}/skew/node_throughput_adaptive.csv"

echo "[5/5] build summary csv + plots"
python3 - << PY
import csv, json
from pathlib import Path
root = Path("${OUTPUT_SKEW_ROOT}")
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
MPLCONFIGDIR=/tmp/mpl python3 scripts/plot_skew_experiment.py --output-root "${OUTPUT_SKEW_ROOT}"

echo "initial_and_skey_query_executing done"
