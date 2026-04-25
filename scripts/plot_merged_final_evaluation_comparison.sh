#!/usr/bin/env bash
set -euo pipefail

OUT="${OUT:-outputs/workflow/final_evaluation/plots/merged_qps_vs_recall_all_conditions.png}"
LOG_DIR="${LOG_DIR:-logs}"

mkdir -p "$(dirname "${OUT}")" "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/plot_merged_final_evaluation_comparison.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[plot_merged_final_evaluation_comparison] log: ${LOG_FILE}"

MPLCONFIGDIR=/tmp/mpl python3 scripts/plot_merged_final_evaluation_comparison.py --out "${OUT}" "$@"

echo "saved merged plots in: ${OUT}"
