#!/usr/bin/env bash
set -euo pipefail

# Generate two query sets from dataset:
# 1) balanced/random
# 2) skewed

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"

# initial
# OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/workflow/query_generation}"
# final
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/workflow/final_queries}"

# initial
# NQ="${NQ:-1000}"

# final
NQ="${NQ:-500}"

TOPK="${TOPK:-100}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-8}"

SKEW_MODE="${SKEW_MODE:-vec_part_hot}"        # vec_part_hot | cluster_iter
SKEW_RATIO="${SKEW_RATIO:-0.90}"
HOT_VEC_PART="${HOT_VEC_PART:--1}"
SKEW_CLUSTERS="${SKEW_CLUSTERS:-10}"
QUERIES_PER_CLUSTER="${QUERIES_PER_CLUSTER:-10}"

LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/query_generation_nq${NQ}_topk${TOPK}_seed${SEED}_mode${SKEW_MODE}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[query_generation] log: ${LOG_FILE}"
python3 scripts/create_skew_workload.py \
  --dataset-dir "${DATASET_DIR}" \
  --output-root "${OUTPUT_ROOT}" \
  --nq "${NQ}" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --vec-parts-ref "${NUM_WORKERS}" \
  --skew-mode "${SKEW_MODE}" \
  --skew-ratio "${SKEW_RATIO}" \
  --hot-vec-part "${HOT_VEC_PART}" \
  --skew-clusters "${SKEW_CLUSTERS}" \
  --queries-per-cluster "${QUERIES_PER_CLUSTER}"

echo "Generated query sets:"
echo "  balanced: ${OUTPUT_ROOT}/balanced"
echo "  skew:     ${OUTPUT_ROOT}/skew"
