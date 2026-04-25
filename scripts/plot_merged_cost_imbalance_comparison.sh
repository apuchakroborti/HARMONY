#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${OUT_DIR:-outputs/workflow/final_evaluation/plots}"
LOG_DIR="${LOG_DIR:-logs}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/plot_merged_cost_imbalance_comparison.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[plot_merged_cost_imbalance_comparison] log: ${LOG_FILE}"

MPLCONFIGDIR=/tmp/mpl python3 scripts/plot_merged_cost_imbalance_comparison.py --out-dir "${OUT_DIR}" "$@"

echo "saved merged cost/imbalance plots in: ${OUT_DIR}"
