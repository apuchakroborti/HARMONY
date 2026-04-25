#!/usr/bin/env bash
set -euo pipefail

# Final evaluation for the residual-quantized implementation on two workloads
# (balanced + skew) using the already selected best partition plan and a list
# of nprobe values. Runs both pruning_off and pruning_on by default.

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
DATASET_NAME="${DATASET_NAME:-$(basename "${DATASET_DIR}")}"
BALANCED_QUERY_DIR="${BALANCED_QUERY_DIR:-outputs/workflow/final_queries/balanced}"
SKEW_QUERY_DIR="${SKEW_QUERY_DIR:-outputs/workflow/final_queries/skew}"
SELECTED_PLAN_JSON="${SELECTED_PLAN_JSON:-outputs/workflow/partition_selection/selected_config/best_plan.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/workflow/quantized_residual_final_evaluation}"

NPROBE_LIST="${NPROBE_LIST:-2 4 8 16 32 64 100}"
TOPK_BALANCED="${TOPK_BALANCED:-100}"
TOPK_SKEW="${TOPK_SKEW:-100}"
SEED="${SEED:-42}"
ALPHA_OVERRIDE="${ALPHA_OVERRIDE:-}"
COMM_WEIGHT="${COMM_WEIGHT:-1.0}"
PREWARM_SIZE="${PREWARM_SIZE:-256}"
ERROR_BOUNDS="${ERROR_BOUNDS:-0.05 0.001 0.0001}"
DB_KEEP_RATIO="${DB_KEEP_RATIO:-0.9999}"
PRUNING_MODES="${PRUNING_MODES:-0 1}"

LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}" bin

NPROBE_TAG="$(echo "${NPROBE_LIST}" | tr ' ' '_' )"
PRUNING_TAGS="$(echo "${PRUNING_MODES}" | tr ' ' '_' )"
KEEP_TAG="$(printf "%.5f" "${DB_KEEP_RATIO}" | tr '.' 'p')"
echo "[quantized_residual_final_evaluation] dataset=${DATASET_DIR}"
echo "[quantized_residual_final_evaluation] selected_plan=${SELECTED_PLAN_JSON}"
echo "[quantized_residual_final_evaluation] nprobe_list=${NPROBE_LIST}"
echo "[quantized_residual_final_evaluation] pruning_modes=${PRUNING_MODES}"
echo "[quantized_residual_final_evaluation] db_keep_ratio=${DB_KEEP_RATIO} error_bounds=${ERROR_BOUNDS}"

for req in \
  "${BALANCED_QUERY_DIR}/queries.bin" \
  "${BALANCED_QUERY_DIR}/gt_topk.bin" \
  "${SKEW_QUERY_DIR}/queries.bin" \
  "${SKEW_QUERY_DIR}/gt_topk.bin" \
  "${SELECTED_PLAN_JSON}"; do
  if [[ ! -f "${req}" ]]; then
    echo "missing required file: ${req}"
    exit 1
  fi
done

if [[ ! -x bin/harmony_residual_quantized_pipeline_cpp || src/harmony_residual_quantized_pipeline.cpp -nt bin/harmony_residual_quantized_pipeline_cpp ]]; then
  echo "building bin/harmony_residual_quantized_pipeline_cpp"
  g++ -std=c++17 -O2 -pthread src/harmony_residual_quantized_pipeline.cpp -o bin/harmony_residual_quantized_pipeline_cpp
fi

resolve_alpha_for_workload() {
  local workload="$1"
  local plan_json="$2"
  python3 - <<'PY' "${workload}" "${plan_json}"
import json
import sys
from pathlib import Path

workload = sys.argv[1]
plan = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
if workload == "balanced":
    print(plan.get("alpha_balanced", plan.get("alpha_used", 0.0)))
else:
    print(plan.get("alpha_skew", plan.get("alpha_used", 0.0)))
PY
}

run_final() {
  local output_root="$1"
  local error_bound="$2"
  local pruning_enabled="$3"
  local workload="$4"
  local qdir="$5"
  local topk="$6"
  local nprobe="$7"

  local pruning_tag="pruning_off"
  if [[ "${pruning_enabled}" == "1" ]]; then
    pruning_tag="pruning_on"
  fi

  local output_variant_dir="${output_root}/${pruning_tag}"
  local run_dir="${output_variant_dir}/runs/${workload}_nprobe${nprobe}"
  local alpha_value="${ALPHA_OVERRIDE}"

  mkdir -p "${output_root}" "${output_variant_dir}" "${output_variant_dir}/runs"
  mkdir -p "${run_dir}"
  ln -sf "$(realpath "${qdir}/queries.bin")" "${run_dir}/queries.bin"
  ln -sf "$(realpath "${qdir}/gt_topk.bin")" "${run_dir}/gt_topk.bin"
  cp "${SELECTED_PLAN_JSON}" "${run_dir}/best_plan.json"

  if [[ -z "${alpha_value}" ]]; then
    alpha_value="$(resolve_alpha_for_workload "${workload}" "${run_dir}/best_plan.json")"
  fi

  local cmd=(
    bin/harmony_residual_quantized_pipeline_cpp final
    --dataset-dir "${DATASET_DIR}"
    --output-dir "${run_dir}"
    --topk "${topk}"
    --nq 1
    --seed "${SEED}"
    --alpha "${alpha_value}"
    --comm-weight "${COMM_WEIGHT}"
    --prewarm-size "${PREWARM_SIZE}"
    --nprobe "${nprobe}"
    --db-keep-ratio "${DB_KEEP_RATIO}"
    --error-bound "${error_bound}"
  )
  if [[ "${pruning_enabled}" == "1" ]]; then
    cmd+=(--enable-pruning)
  fi

  echo "[final] error_bound=${error_bound} pruning=${pruning_tag} workload=${workload} nprobe=${nprobe} topk=${topk} alpha=${alpha_value}"
  "${cmd[@]}"
  echo "${DATASET_NAME},${workload},${qdir},${nprobe},${topk},${DB_KEEP_RATIO},${error_bound},${run_dir}" >> "${RUN_MANIFEST}"
}

aggregate_results() {
  local run_manifest="$1"
  local results_csv="$2"
  local pruning_tag="$3"
  python3 - <<'PY' "${run_manifest}" "${results_csv}" "${pruning_tag}"
import csv
import json
import struct
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
out_csv = Path(sys.argv[2])
pruning_tag = sys.argv[3]


def read_queries_header(path: Path):
    with path.open("rb") as f:
        raw = f.read(8)
    if len(raw) != 8:
        return 0, 0
    return struct.unpack("ii", raw)


rows_out = []
with manifest.open("r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        run_dir = Path(row["run_dir"])
        metrics_path = run_dir / "quantized_final_metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        nq, dim = read_queries_header(run_dir / "queries.bin")
        rows_out.append({
            "dataset": row["dataset"],
            "workload": row["workload"],
            "nprobe": int(row["nprobe"]),
            "topk": int(row["topk"]),
            "nq": nq,
            "dim": dim,
            "db_keep_ratio": float(row["db_keep_ratio"]),
            "error_bound": float(row["error_bound"]),
            "pruning_tag": pruning_tag,
            "pruning_enabled": 1 if pruning_tag == "pruning_on" else 0,
            "plan": metrics.get("plan", ""),
            "dim_parts": int(metrics.get("dim_parts", 0)),
            "vec_parts": int(metrics.get("vec_parts", 0)),
            "alpha_used": float(metrics.get("alpha_used", 0.0)),
            "alpha_profile": metrics.get("alpha_profile", ""),
            "qps": float(metrics.get("qps", 0.0)),
            "recall_at_k": float(metrics.get("recall_at_k", 0.0)),
            "total_comp": float(metrics.get("total_comp", 0.0)),
            "total_comm": float(metrics.get("total_comm", 0.0)),
            "imbalance": float(metrics.get("imbalance", 0.0)),
            "total_cost": float(metrics.get("total_cost", 0.0)),
            "original_fp_bytes": int(metrics.get("original_fp_bytes", 0)),
            "centroid_vector_bytes": int(metrics.get("centroid_vector_bytes", 0)),
            "quantized_value_bytes": int(metrics.get("quantized_value_bytes", 0)),
            "centroid_id_bytes": int(metrics.get("centroid_id_bytes", 0)),
            "original_total_bytes": int(metrics.get("original_total_bytes", 0)),
            "quantized_total_bytes": int(metrics.get("quantized_total_bytes", 0)),
            "original_bits_per_dim": int(metrics.get("original_bits_per_dim", 32)),
            "quantized_bits_per_dim": int(metrics.get("quantized_bits_per_dim", 8)),
            "quantized_storage_ratio": float(metrics.get("quantized_storage_ratio", 0.0)),
            "run_dir": str(run_dir),
        })

rows_out.sort(key=lambda r: (r["workload"], r["nprobe"]))
fieldnames = [
    "dataset", "workload", "nprobe", "topk", "nq", "dim", "db_keep_ratio", "error_bound",
    "pruning_tag", "pruning_enabled", "plan", "dim_parts", "vec_parts", "alpha_used",
    "alpha_profile", "qps", "recall_at_k", "total_comp", "total_comm",
    "imbalance", "total_cost", "original_fp_bytes", "centroid_vector_bytes", "quantized_value_bytes",
    "centroid_id_bytes", "original_total_bytes", "quantized_total_bytes", "original_bits_per_dim",
    "quantized_bits_per_dim", "quantized_storage_ratio", "run_dir"
]
with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows_out)

print(f"saved quantized final evaluation csv: {out_csv}")
PY
}

for ERROR_BOUND in ${ERROR_BOUNDS}; do
  EB_TAG="$(printf "%s" "${ERROR_BOUND}" | tr '.' 'p')"
  EB_OUTPUT_ROOT="${OUTPUT_ROOT}/eb_${EB_TAG}"
  LOG_FILE="${LOG_DIR}/quantized_residual_final_eval_${DATASET_NAME}_pruning${PRUNING_TAGS}_nprobe${NPROBE_TAG}_seed${SEED}_keep${KEEP_TAG}_eb${EB_TAG}.log"
  {
    echo "[quantized_residual_final_evaluation] log: ${LOG_FILE}"
    echo "[quantized_residual_final_evaluation] output_root=${EB_OUTPUT_ROOT}"
    echo "[quantized_residual_final_evaluation] error_bound=${ERROR_BOUND}"

    for pruning_enabled in ${PRUNING_MODES}; do
      pruning_tag="pruning_off"
      if [[ "${pruning_enabled}" == "1" ]]; then
        pruning_tag="pruning_on"
      fi

      output_variant_dir="${EB_OUTPUT_ROOT}/${pruning_tag}"
      mkdir -p "${output_variant_dir}" "${output_variant_dir}/runs"
      echo "[quantized_residual_final_evaluation] pruning=${pruning_tag}"

      RUN_MANIFEST="${output_variant_dir}/run_manifest.csv"
      echo "dataset,workload,query_dir,nprobe,topk,db_keep_ratio,error_bound,run_dir" > "${RUN_MANIFEST}"

      for nprobe in ${NPROBE_LIST}; do
        run_final "${EB_OUTPUT_ROOT}" "${ERROR_BOUND}" "${pruning_enabled}" "balanced" "${BALANCED_QUERY_DIR}" "${TOPK_BALANCED}" "${nprobe}"
        run_final "${EB_OUTPUT_ROOT}" "${ERROR_BOUND}" "${pruning_enabled}" "skew" "${SKEW_QUERY_DIR}" "${TOPK_SKEW}" "${nprobe}"
      done

      RESULTS_CSV="${output_variant_dir}/quantized_final_eval_results_${pruning_tag}.csv"
      aggregate_results "${RUN_MANIFEST}" "${RESULTS_CSV}" "${pruning_tag}"

      echo "saved: ${RUN_MANIFEST}"
      echo "saved: ${RESULTS_CSV}"
    done
  } > >(tee -a "${LOG_FILE}") 2>&1
done
