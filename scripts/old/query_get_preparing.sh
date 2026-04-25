#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
OUTPUT_INITIAL="${OUTPUT_INITIAL:-outputs/harmony_cpp}"
OUTPUT_SKEW_ROOT="${OUTPUT_SKEW_ROOT:-outputs/harmony_skew}"
NQ_INITIAL="${NQ_INITIAL:-100}"
NQ_SKEW="${NQ_SKEW:-100}"
TOPK="${TOPK:-10}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-8}"
SKEW_RATIO="${SKEW_RATIO:-0.85}"
HOT_VEC_PART="${HOT_VEC_PART:--1}"
VEC_PARTS_REF="${VEC_PARTS_REF:-${NUM_WORKERS}}"
SKEW_MODE="${SKEW_MODE:-cluster_iter}"
SKEW_CLUSTERS="${SKEW_CLUSTERS:-10}"
QUERIES_PER_CLUSTER="${QUERIES_PER_CLUSTER:-10}"

BIN_DIR="${BIN_DIR:-bin}"
BIN_PATH="${BIN_DIR}/harmony_pipeline_cpp"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${BIN_DIR}" "${OUTPUT_INITIAL}" "${OUTPUT_SKEW_ROOT}" "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/query_get_preparing_nqInit${NQ_INITIAL}_nqSkew${NQ_SKEW}_topk${TOPK}_seed${SEED}_mode${SKEW_MODE}_clusters${SKEW_CLUSTERS}_qpc${QUERIES_PER_CLUSTER}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[query_get_preparing] log: ${LOG_FILE}"
echo "[1/3] build c++ binary"
g++ -std=c++17 -O2 -pthread src/harmony_pipeline.cpp -o "${BIN_PATH}"

echo "[2/3] prepare initial query set"
"${BIN_PATH}" prepare \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_INITIAL}" \
  --nq "${NQ_INITIAL}" \
  --topk "${TOPK}" \
  --seed "${SEED}"

echo "[3/3] prepare balanced+skew query sets"
python3 scripts/create_skew_workload.py \
  --dataset-dir "${DATASET_DIR}" \
  --output-root "${OUTPUT_SKEW_ROOT}" \
  --nq "${NQ_SKEW}" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --vec-parts-ref "${VEC_PARTS_REF}" \
  --skew-mode "${SKEW_MODE}" \
  --skew-clusters "${SKEW_CLUSTERS}" \
  --queries-per-cluster "${QUERIES_PER_CLUSTER}" \
  --skew-ratio "${SKEW_RATIO}" \
  --hot-vec-part "${HOT_VEC_PART}"

echo "query_get_preparing done"
