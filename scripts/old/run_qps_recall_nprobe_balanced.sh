#!/usr/bin/env bash
set -euo pipefail

# Balanced time-accuracy benchmark:
# Same query set + same plan, sweep nprobe, record QPS/Recall.

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
DATASET_NAME="${DATASET_NAME:-cifar60k}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/qps_recall_balanced}"
BALANCED_DIR="${BALANCED_DIR:-${OUTPUT_ROOT}/balanced}"

# Default benchmark settings (edit here)
# NQ="${NQ:-100}"
# This is for for the initial testing and partition selection
NQ="${NQ:-1000}"
#This is for the final testing
# NQ="${NQ:-500}"

TOPK="${TOPK:-10}"
NPROBE_LIST="${NPROBE_LIST:-10 20 30 40 60 80}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PLANS="${PLANS:-8x1 4x2 2x4 1x8}"
SEED="${SEED:-42}"
METHOD_NAME="${METHOD_NAME:-Baseline}"

ALPHA="${ALPHA:-1e-5}"
COMM_WEIGHT="${COMM_WEIGHT:-1.0}"
PREWARM_SIZE="${PREWARM_SIZE:-256}"
ENABLE_PRUNING="${ENABLE_PRUNING:-0}"

BIN_DIR="${BIN_DIR:-bin}"
BIN_PATH="${BIN_DIR}/harmony_pipeline_cpp"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${BIN_DIR}" "${OUTPUT_ROOT}" "${BALANCED_DIR}" "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/qps_recall_nprobe_balanced_dataset${DATASET_NAME}_nq${NQ}_topk${TOPK}_seed${SEED}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[qps_recall_nprobe_balanced] log: ${LOG_FILE}"

echo "[1/5] build C++ binary"
g++ -std=c++17 -O2 -pthread src/harmony_pipeline.cpp -o "${BIN_PATH}"

echo "[2/5] prepare fixed balanced query set (NQ=${NQ})"
"${BIN_PATH}" prepare \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${BALANCED_DIR}" \
  --nq "${NQ}" \
  --topk "${TOPK}" \
  --seed "${SEED}"

echo "[3/5] evaluate plans on same balanced query set and pick best plan"
"${BIN_PATH}" evaluate \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${BALANCED_DIR}" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --num-workers "${NUM_WORKERS}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}" \
  --nprobe "${NUM_WORKERS}" \
  $([[ "${ENABLE_PRUNING}" == "1" ]] && echo "--enable-pruning") \
  --plans ${PLANS}

BEST_PLAN_JSON="${BALANCED_DIR}/best_plan.json"
if [[ ! -f "${BEST_PLAN_JSON}" ]]; then
  echo "missing best plan: ${BEST_PLAN_JSON}" >&2
  exit 1
fi

RESULT_CSV="${OUTPUT_ROOT}/qps_recall_vs_nprobe_balanced.csv"
echo "method,dataset,nq,topk,plan,nprobe,qps,recall_at_k,total_cost,total_comp,total_comm,imbalance" > "${RESULT_CSV}"

echo "[4/5] sweep nprobe values: ${NPROBE_LIST}"
for NP in ${NPROBE_LIST}; do
  echo "  - nprobe=${NP}"
  "${BIN_PATH}" final \
    --dataset-dir "${DATASET_DIR}" \
    --output-dir "${BALANCED_DIR}" \
    --topk "${TOPK}" \
    --seed "${SEED}" \
    --alpha "${ALPHA}" \
    --comm-weight "${COMM_WEIGHT}" \
    --prewarm-size "${PREWARM_SIZE}" \
    --nprobe "${NP}" \
    $([[ "${ENABLE_PRUNING}" == "1" ]] && echo "--enable-pruning")

  python3 - << PY
import json
from pathlib import Path
m = json.loads(Path("${BALANCED_DIR}/final_metrics.json").read_text())
row = [
    "${METHOD_NAME}",
    "${DATASET_NAME}",
    "${NQ}",
    "${TOPK}",
    m.get("plan", ""),
    "${NP}",
    str(m.get("qps", "")),
    str(m.get("recall_at_10", "")),
    str(m.get("total_cost", "")),
    str(m.get("total_comp", "")),
    str(m.get("total_comm", "")),
    str(m.get("imbalance", "")),
]
with Path("${RESULT_CSV}").open("a", encoding="utf-8") as f:
    f.write(",".join(row) + "\n")
PY

  cp "${BALANCED_DIR}/final_metrics.json" "${OUTPUT_ROOT}/final_metrics_nprobe_${NP}.json"
  cp "${BALANCED_DIR}/per_query_metrics_final.csv" "${OUTPUT_ROOT}/per_query_metrics_nprobe_${NP}.csv"
done

echo "[4.5/5] plot line graph (QPS vs Recall@K)"
MPLCONFIGDIR=/tmp/mpl python3 scripts/plot_qps_recall_line_compare.py \
  --inputs "${METHOD_NAME}:${RESULT_CSV}" \
  --title "Balanced Workload QPS vs Recall@K" \
  --out "${OUTPUT_ROOT}/balanced_qps_vs_recall_line.png"

echo "[5/5] done"
echo "results csv: ${RESULT_CSV}"
cat "${RESULT_CSV}"
