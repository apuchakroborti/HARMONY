#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/harmony_cpp}"
NQ="${NQ:-20}"
TOPK="${TOPK:-10}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-6}"
ALPHA="${ALPHA:-1e-6}"
COMM_WEIGHT="${COMM_WEIGHT:-1.0}"
PREWARM_SIZE="${PREWARM_SIZE:-256}"
PLANS="${PLANS:-6x1 3x2 2x3 1x6}"

BIN_DIR="bin"
BIN_PATH="${BIN_DIR}/harmony_pipeline_cpp"
mkdir -p "${BIN_DIR}" "${OUTPUT_DIR}"
PREP_META="${OUTPUT_DIR}/prepare_meta.json"
QUERIES_BIN="${OUTPUT_DIR}/queries.bin"
GT_BIN="${OUTPUT_DIR}/gt_topk.bin"
QUERY_IDS_TXT="${OUTPUT_DIR}/query_ids.txt"

echo "[0/3] BUILD: compile C++ pipeline"
g++ -std=c++17 -O2 -pthread src/harmony_pipeline.cpp -o "${BIN_PATH}"

RUN_PREPARE=1
if [[ -f "${PREP_META}" && -f "${QUERIES_BIN}" && -f "${GT_BIN}" && -f "${QUERY_IDS_TXT}" ]]; then
  PREV_NQ="$(grep -oE '"nq"[[:space:]]*:[[:space:]]*[0-9]+' "${PREP_META}" | grep -oE '[0-9]+' | head -n1 || true)"
  if [[ -n "${PREV_NQ}" && "${PREV_NQ}" == "${NQ}" ]]; then
    RUN_PREPARE=0
  fi
fi

if [[ "${RUN_PREPARE}" -eq 1 ]]; then
  echo "[1/3] PREPARE: sample queries + compute ground truth"
  "${BIN_PATH}" prepare \
    --dataset-dir "${DATASET_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --nq "${NQ}" \
    --topk "${TOPK}" \
    --seed "${SEED}"
else
  echo "[1/3] PREPARE: skipped (existing prepared files match NQ=${NQ})"
fi

echo "[2/3] EVALUATE: test partition plans + cost model"
"${BIN_PATH}" evaluate \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --num-workers "${NUM_WORKERS}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}" \
  --plans ${PLANS}

echo "[3/3] FINAL: run best plan and report QPS + recall@10"
"${BIN_PATH}" final \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --topk "${TOPK}" \
  --seed "${SEED}" \
  --alpha "${ALPHA}" \
  --comm-weight "${COMM_WEIGHT}" \
  --prewarm-size "${PREWARM_SIZE}"

echo "Done. See outputs in ${OUTPUT_DIR}"
