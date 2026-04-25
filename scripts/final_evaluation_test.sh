#!/usr/bin/env bash
set -euo pipefail

# Final evaluation on two workloads (balanced + skew)
# using the selected best partition plan and a list of nprobe values.

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
DATASET_NAME="${DATASET_NAME:-$(basename "${DATASET_DIR}")}"
BALANCED_QUERY_DIR="${BALANCED_QUERY_DIR:-outputs/workflow/final_queries/balanced}"
SKEW_QUERY_DIR="${SKEW_QUERY_DIR:-outputs/workflow/final_queries/skew}"
SELECTED_PLAN_JSON="${SELECTED_PLAN_JSON:-outputs/workflow/partition_selection/selected_config/best_plan.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/workflow/final_evaluation}"

# NPROBE_LIST="${NPROBE_LIST:-1 2 3 4 6 8}"
NPROBE_LIST="${NPROBE_LIST:-2 4 8 16 32 64 100}"
# TOPK_BALANCED="${TOPK_BALANCED:-10}"
TOPK_BALANCED="${TOPK_BALANCED:-100}"
TOPK_SKEW="${TOPK_SKEW:-100}"
SEED="${SEED:-42}"
# If ALPHA_OVERRIDE is set, use it for both workloads.
# Otherwise read alpha_balanced / alpha_skew from best_plan.json.
ALPHA_OVERRIDE="${ALPHA_OVERRIDE:-}"
COMM_WEIGHT="${COMM_WEIGHT:-1.0}"
PREWARM_SIZE="${PREWARM_SIZE:-256}"
# ENABLE_PRUNING="${ENABLE_PRUNING:-0}"
ENABLE_PRUNING="${ENABLE_PRUNING:-1}"

LOG_DIR="${LOG_DIR:-logs}"
PRUNING_TAG="pruning_off"
if [[ "${ENABLE_PRUNING}" == "1" ]]; then
  PRUNING_TAG="pruning_on"
fi
OUTPUT_VARIANT_DIR="${OUTPUT_ROOT}/${PRUNING_TAG}"

mkdir -p "${OUTPUT_ROOT}" "${OUTPUT_VARIANT_DIR}" "${OUTPUT_VARIANT_DIR}/runs" "${LOG_DIR}" bin

NPROBE_TAG="$(echo "${NPROBE_LIST}" | tr ' ' '_' )"
LOG_FILE="${LOG_DIR}/final_eval_${DATASET_NAME}_${PRUNING_TAG}_nprobe${NPROBE_TAG}_seed${SEED}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[final_evaluation] log: ${LOG_FILE}"
echo "[final_evaluation] pruning=${PRUNING_TAG}"

for req in "${BALANCED_QUERY_DIR}/queries.bin" "${BALANCED_QUERY_DIR}/gt_topk.bin" "${SKEW_QUERY_DIR}/queries.bin" "${SKEW_QUERY_DIR}/gt_topk.bin" "${SELECTED_PLAN_JSON}"; do
  if [[ ! -f "$req" ]]; then
    echo "missing required file: $req"
    exit 1
  fi
done

if [[ ! -x bin/harmony_pipeline_cpp ]]; then
  echo "building bin/harmony_pipeline_cpp"
  g++ -std=c++17 -O2 -pthread src/harmony_pipeline.cpp -o bin/harmony_pipeline_cpp
fi

RUN_MANIFEST="${OUTPUT_VARIANT_DIR}/run_manifest.csv"
echo "dataset,workload,query_dir,nprobe,topk,run_dir" > "${RUN_MANIFEST}"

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
  local workload="$1"
  local qdir="$2"
  local topk="$3"
  local nprobe="$4"
  local run_dir="${OUTPUT_VARIANT_DIR}/runs/${workload}_nprobe${nprobe}"
  local alpha_value="${ALPHA_OVERRIDE}"

  mkdir -p "${run_dir}"
  ln -sf "$(realpath "${qdir}/queries.bin")" "${run_dir}/queries.bin"
  ln -sf "$(realpath "${qdir}/gt_topk.bin")" "${run_dir}/gt_topk.bin"
  cp "${SELECTED_PLAN_JSON}" "${run_dir}/best_plan.json"
  if [[ -z "${alpha_value}" ]]; then
    alpha_value="$(resolve_alpha_for_workload "${workload}" "${run_dir}/best_plan.json")"
  fi

  local cmd=(
    bin/harmony_pipeline_cpp final
    --dataset-dir "${DATASET_DIR}"
    --output-dir "${run_dir}"
    --topk "${topk}"
    --nq 1
    --seed "${SEED}"
    --alpha "${alpha_value}"
    --comm-weight "${COMM_WEIGHT}"
    --prewarm-size "${PREWARM_SIZE}"
    --nprobe "${nprobe}"
  )
  if [[ "${ENABLE_PRUNING}" == "1" ]]; then
    cmd+=(--enable-pruning)
  fi

  echo "[final] workload=${workload} nprobe=${nprobe} topk=${topk} alpha=${alpha_value}"
  "${cmd[@]}"
  echo "${DATASET_NAME},${workload},${qdir},${nprobe},${topk},${run_dir}" >> "${RUN_MANIFEST}"
}

for nprobe in ${NPROBE_LIST}; do
  run_final "balanced" "${BALANCED_QUERY_DIR}" "${TOPK_BALANCED}" "${nprobe}"
  run_final "skew" "${SKEW_QUERY_DIR}" "${TOPK_SKEW}" "${nprobe}"
done

RESULTS_CSV="${OUTPUT_VARIANT_DIR}/final_eval_results_${PRUNING_TAG}.csv"
python3 - <<'PY' "${RUN_MANIFEST}" "${RESULTS_CSV}" "${PRUNING_TAG}"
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
        mpath = run_dir / "final_metrics.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        nq, dim = read_queries_header(run_dir / "queries.bin")
        rows_out.append({
            "dataset": row["dataset"],
            "workload": row["workload"],
            "nprobe": int(row["nprobe"]),
            "topk": int(row["topk"]),
            "nq": nq,
            "dim": dim,
            "pruning_tag": pruning_tag,
            "pruning_enabled": 1 if pruning_tag == "pruning_on" else 0,
            "plan": m.get("plan", ""),
            "alpha_used": float(m.get("alpha_used", 0.0)),
            "alpha_profile": m.get("alpha_profile", ""),
            "qps": float(m.get("qps", 0.0)),
            "recall_at_k": float(m.get("recall_at_10", 0.0)),
            "total_comp": float(m.get("total_comp", 0.0)),
            "total_comm": float(m.get("total_comm", 0.0)),
            "imbalance": float(m.get("imbalance", 0.0)),
            "total_cost": float(m.get("total_cost", 0.0)),
            "overall_node_throughput": float(m.get("overall_node_throughput", 0.0)),
            "run_dir": str(run_dir),
        })

rows_out.sort(key=lambda r: (r["workload"], r["nprobe"]))
fieldnames = [
    "dataset", "workload", "nprobe", "topk", "nq", "dim", "pruning_tag", "pruning_enabled", "plan",
    "alpha_used", "alpha_profile", "qps", "recall_at_k", "total_comp",
    "total_comm", "imbalance", "total_cost", "overall_node_throughput", "run_dir"
]
with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows_out)

print(f"saved final evaluation csv: {out_csv}")
PY

echo "saved: ${RUN_MANIFEST}"
echo "saved: ${RESULTS_CSV}"
