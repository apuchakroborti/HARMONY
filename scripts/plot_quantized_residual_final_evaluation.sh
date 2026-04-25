#!/usr/bin/env bash
set -euo pipefail

# Plot final evaluation outputs for the residual-quantized pipeline.

QUANTIZED_ROOT="${QUANTIZED_ROOT:-outputs/workflow/quantized_residual_final_evaluation}"
ERROR_BOUND_TAG="${ERROR_BOUND_TAG:-eb_0p001}"
RESULTS_CSV="${RESULTS_CSV:-${QUANTIZED_ROOT}/${ERROR_BOUND_TAG}/pruning_off/quantized_final_eval_results_pruning_off.csv}"
COMPARE_RESULTS_CSV="${COMPARE_RESULTS_CSV:-${QUANTIZED_ROOT}/${ERROR_BOUND_TAG}/pruning_on/quantized_final_eval_results_pruning_on.csv}"
OUT_DIR="${OUT_DIR:-${QUANTIZED_ROOT}/${ERROR_BOUND_TAG}/plots}"
BASE_LABEL="${BASE_LABEL:-w/o pruning}"
COMPARE_LABEL="${COMPARE_LABEL:-w/ pruning}"
LOG_DIR="${LOG_DIR:-logs}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

TAG="$(basename "${RESULTS_CSV}" .csv)"
LOG_FILE="${LOG_DIR}/plot_quantized_residual_final_evaluation_${TAG}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[plot_quantized_residual_final_evaluation] log: ${LOG_FILE}"

if [[ ! -f "${RESULTS_CSV}" ]]; then
  echo "missing results csv: ${RESULTS_CSV}"
  exit 1
fi

cmd=(
  python3 scripts/plot_final_evaluation_results.py
  --results-csv "${RESULTS_CSV}"
  --base-label "${BASE_LABEL}"
  --compare-label "${COMPARE_LABEL}"
  --out-dir "${OUT_DIR}"
)

if [[ -n "${COMPARE_RESULTS_CSV}" ]]; then
  if [[ ! -f "${COMPARE_RESULTS_CSV}" ]]; then
    echo "missing compare results csv: ${COMPARE_RESULTS_CSV}"
    exit 1
  fi
  cmd+=(--compare-results-csv "${COMPARE_RESULTS_CSV}")
fi

MPLCONFIGDIR=/tmp/mpl "${cmd[@]}"

echo "saved plots in: ${OUT_DIR}"
