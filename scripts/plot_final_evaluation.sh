#!/usr/bin/env bash
set -euo pipefail

# Plot final evaluation outputs from final_eval_results.csv

# RESULTS_CSV="${RESULTS_CSV:-outputs/workflow/final_evaluation/final_eval_results.csv}"
RESULTS_CSV="${RESULTS_CSV:-outputs/workflow/final_evaluation/pruning_off/final_eval_results_pruning_off.csv}"
COMPARE_RESULTS_CSV="${COMPARE_RESULTS_CSV:-outputs/workflow/final_evaluation/pruning_on/final_eval_results_pruning_on.csv}"
OUT_DIR="${OUT_DIR:-outputs/workflow/final_evaluation/plots}"
LOG_DIR="${LOG_DIR:-logs}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

TAG="$(basename "${RESULTS_CSV}" .csv)"
LOG_FILE="${LOG_DIR}/plot_final_evaluation_${TAG}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[plot_final_evaluation] log: ${LOG_FILE}"

if [[ ! -f "${RESULTS_CSV}" ]]; then
  echo "missing results csv: ${RESULTS_CSV}"
  exit 1
fi

cmd=(
  python3 scripts/plot_final_evaluation_results.py
  --results-csv "${RESULTS_CSV}"
  --base-label "w/o pruning"
  --compare-label "w/ pruning"
  --out-dir "${OUT_DIR}"
)

if [[ -n "${COMPARE_RESULTS_CSV}" ]]; then
  if [[ ! -f "${COMPARE_RESULTS_CSV}" ]]; then
    echo "missing compare results csv: ${COMPARE_RESULTS_CSV}"
    exit 1
  fi
  cmd+=(--compare-results-csv "${COMPARE_RESULTS_CSV}")
fi

"${cmd[@]}"

echo "saved plots in: ${OUT_DIR}"
