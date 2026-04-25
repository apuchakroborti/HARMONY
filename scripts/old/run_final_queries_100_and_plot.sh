#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
NQ_INITIAL="${NQ_INITIAL:-100}"
NQ_SKEW="${NQ_SKEW:-100}"
TOPK="${TOPK:-10}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PLANS="${PLANS:-8x1 4x2 2x4 1x8}"
FIXED_PLAN="${FIXED_PLAN:-2x4}"
NPROBE="${NPROBE:-${NUM_WORKERS}}"
ENABLE_PRUNING="${ENABLE_PRUNING:-0}"

# user asked hot-vector skew and higher quantity
SKEW_MODE="${SKEW_MODE:-vec_part_hot}"
SKEW_RATIO="${SKEW_RATIO:-0.90}"
HOT_VEC_PART="${HOT_VEC_PART:--1}"

OUTPUT_INITIAL="${OUTPUT_INITIAL:-outputs/harmony_cpp}"
OUTPUT_SKEW_ROOT="${OUTPUT_SKEW_ROOT:-outputs/harmony_skew}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/run_final_queries_100_and_plot_nqI${NQ_INITIAL}_nqS${NQ_SKEW}_nw${NUM_WORKERS}_seed${SEED}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[run_final_queries_100_and_plot] log: ${LOG_FILE}"

echo "[1/4] prepare 100 random + 100 skew queries"
DATASET_DIR="${DATASET_DIR}" \
NQ_INITIAL="${NQ_INITIAL}" \
NQ_SKEW="${NQ_SKEW}" \
TOPK="${TOPK}" \
SEED="${SEED}" \
NUM_WORKERS="${NUM_WORKERS}" \
SKEW_MODE="${SKEW_MODE}" \
SKEW_RATIO="${SKEW_RATIO}" \
HOT_VEC_PART="${HOT_VEC_PART}" \
VEC_PARTS_REF="${NUM_WORKERS}" \
bash scripts/query_get_preparing.sh

echo "[2/4] evaluate plans and select best by total cost"
DATASET_DIR="${DATASET_DIR}" \
TOPK="${TOPK}" \
SEED="${SEED}" \
NUM_WORKERS="${NUM_WORKERS}" \
PLANS="${PLANS}" \
NPROBE="${NPROBE}" \
ENABLE_PRUNING="${ENABLE_PRUNING}" \
OUTPUT_INITIAL="${OUTPUT_INITIAL}" \
OUTPUT_SKEW_ROOT="${OUTPUT_SKEW_ROOT}" \
bash scripts/evaluate_partion_plan_cost_model.sh

echo "[3/4] execute final queries (initial + skew fixed/adaptive)"
DATASET_DIR="${DATASET_DIR}" \
TOPK="${TOPK}" \
SEED="${SEED}" \
NUM_WORKERS="${NUM_WORKERS}" \
NPROBE="${NPROBE}" \
ENABLE_PRUNING="${ENABLE_PRUNING}" \
FIXED_PLAN="${FIXED_PLAN}" \
OUTPUT_INITIAL="${OUTPUT_INITIAL}" \
OUTPUT_SKEW_ROOT="${OUTPUT_SKEW_ROOT}" \
bash scripts/initial_and_skey_query_executing.sh

echo "[4/4] python visualization (bar + line charts)"
MPLCONFIGDIR=/tmp/mpl python3 scripts/visualize_final_queries.py \
  --initial-dir "${OUTPUT_INITIAL}" \
  --skew-dir "${OUTPUT_SKEW_ROOT}/skew" \
  --out-dir "${OUTPUT_SKEW_ROOT}/final_plots"

echo "Done. Final metrics + plots are ready."
