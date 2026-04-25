#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
OUTPUT_INITIAL="${OUTPUT_INITIAL:-outputs/harmony_cpp}"
OUTPUT_SKEW_ROOT="${OUTPUT_SKEW_ROOT:-outputs/harmony_skew}"
TOPK="${TOPK:-10}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-8}"
# Hybrid-preference default alpha (keeps imbalance penalty meaningful
# without forcing pure dimension-only plans to always win).
ALPHA="${ALPHA:-1e-5}"
ALPHA_CANDIDATES="${ALPHA_CANDIDATES:-}"
COMM_WEIGHT="${COMM_WEIGHT:-1.0}"
PREWARM_SIZE="${PREWARM_SIZE:-256}"
NPROBE="${NPROBE:-${NUM_WORKERS}}"
ENABLE_PRUNING="${ENABLE_PRUNING:-0}"
# PLANS="${PLANS:-6x1 3x2 2x3 1x6}"
PLANS="${PLANS:-8x1 4x2 2x4 1x8}"

BIN_DIR="${BIN_DIR:-bin}"
BIN_PATH="${BIN_DIR}/harmony_pipeline_cpp"
LOG_DIR="${LOG_DIR:-logs}"
PLAN_TAG="$(echo "${PLANS}" | tr ' ' '_' | tr -cd '[:alnum:]_x')"
mkdir -p "${BIN_DIR}" "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/evaluate_partion_plan_cost_model_topk${TOPK}_seed${SEED}_nw${NUM_WORKERS}_plans${PLAN_TAG}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[evaluate_partion_plan_cost_model] log: ${LOG_FILE}"
if [[ ! -x "${BIN_PATH}" ]]; then
  echo "binary not found; building ${BIN_PATH}"
  g++ -std=c++17 -O2 -pthread src/harmony_pipeline.cpp -o "${BIN_PATH}"
fi

echo "[1/3] evaluate initial workload"
"${BIN_PATH}" evaluate \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_INITIAL}" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --num-workers "${NUM_WORKERS}" \
  --alpha "${ALPHA}" \
  $([[ -n "${ALPHA_CANDIDATES}" ]] && echo "--alpha-candidates ${ALPHA_CANDIDATES}") \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}" \
  --nprobe "${NPROBE}" \
  $([[ "${ENABLE_PRUNING}" == "1" ]] && echo "--enable-pruning") \
  --plans ${PLANS}

# echo "[2/3] evaluate balanced workload"
# "${BIN_PATH}" evaluate \
#   --dataset-dir "${DATASET_DIR}" \
#   --output-dir "${OUTPUT_SKEW_ROOT}/balanced" \
#   --topk "${TOPK}" \
#   --seed "${SEED}" \
#   --num-workers "${NUM_WORKERS}" \
#   --alpha "${ALPHA}" \
#   $([[ -n "${ALPHA_CANDIDATES}" ]] && echo "--alpha-candidates ${ALPHA_CANDIDATES}") \
#   --comm-weight "${COMM_WEIGHT}" \
#   --prewarm-size "${PREWARM_SIZE}" \
#   --nprobe "${NPROBE}" \
#   $([[ "${ENABLE_PRUNING}" == "1" ]] && echo "--enable-pruning") \
#   --plans ${PLANS}

# echo "[3/3] evaluate skew workload"
# "${BIN_PATH}" evaluate \
#   --dataset-dir "${DATASET_DIR}" \
#   --output-dir "${OUTPUT_SKEW_ROOT}/skew" \
#   --topk "${TOPK}" \
#   --seed "${SEED}" \
#   --num-workers "${NUM_WORKERS}" \
#   --alpha "${ALPHA}" \
#   $([[ -n "${ALPHA_CANDIDATES}" ]] && echo "--alpha-candidates ${ALPHA_CANDIDATES}") \
#   --comm-weight "${COMM_WEIGHT}" \
#   --prewarm-size "${PREWARM_SIZE}" \
#   --nprobe "${NPROBE}" \
#   $([[ "${ENABLE_PRUNING}" == "1" ]] && echo "--enable-pruning") \
#   --plans ${PLANS}

echo "evaluate_partion_plan_cost_model done"
