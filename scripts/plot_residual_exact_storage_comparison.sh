#!/usr/bin/env bash
set -euo pipefail

# Plot storage comparison for the residual-exact pipeline.

RESULTS_CSV="${RESULTS_CSV:-outputs/workflow/residual_exact_final_evaluation/pruning_off/residual_final_eval_results_pruning_off.csv}"
OUT_DIR="${OUT_DIR:-outputs/workflow/residual_exact_final_evaluation/plots}"
OUT_FILE="${OUT_FILE:-${OUT_DIR}/residual_storage_comparison.png}"
LOG_DIR="${LOG_DIR:-logs}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

TAG="$(basename "${RESULTS_CSV}" .csv)"
LOG_FILE="${LOG_DIR}/plot_residual_exact_storage_${TAG}.log"
exec > >(tee "${LOG_FILE}") 2>&1

echo "[plot_residual_exact_storage] log: ${LOG_FILE}"

if [[ ! -f "${RESULTS_CSV}" ]]; then
  echo "missing results csv: ${RESULTS_CSV}"
  exit 1
fi

MPLCONFIGDIR=/tmp/mpl python3 scripts/plot_residual_storage_comparison.py \
  --results-csv "${RESULTS_CSV}" \
  --out "${OUT_FILE}"

echo "saved storage plot in: ${OUT_FILE}"
