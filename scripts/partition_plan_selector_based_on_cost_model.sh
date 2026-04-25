#!/usr/bin/env bash
set -euo pipefail

# Select best partition plan using BOTH balanced and skew workloads
# by minimizing combined total_cost.

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
BALANCED_QUERY_DIR="${BALANCED_QUERY_DIR:-outputs/workflow/query_generation/balanced}"
SKEW_QUERY_DIR="${SKEW_QUERY_DIR:-outputs/workflow/query_generation/skew}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/workflow/partition_selection}"

NUM_WORKERS="${NUM_WORKERS:-8}"
PLANS="${PLANS:-8x1 4x2 2x4 1x8}"
NPROBE="${NPROBE:-64}"
TOPK="${TOPK:-100}"
SEED="${SEED:-42}"
# Use separate fixed alphas for balanced and skew workloads so a hybrid plan
# can remain competitive across both query loads.
ALPHA_BALANCED="${ALPHA_BALANCED:-1.2e-6}"
ALPHA_SKEW="${ALPHA_SKEW:-1.0e-6}"
COMM_WEIGHT="${COMM_WEIGHT:-1.0}"
PREWARM_SIZE="${PREWARM_SIZE:-256}"
ENABLE_PRUNING="${ENABLE_PRUNING:-0}"

LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}" bin

PLANS_TAG="$(echo "${PLANS}" | tr ' ' '_' )"
LOG_FILE="${LOG_DIR}/partition_selector_nprobe${NPROBE}_nw${NUM_WORKERS}_plans${PLANS_TAG}_topk${TOPK}_seed${SEED}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[partition_selector] log: ${LOG_FILE}"
echo "[partition_selector] ALPHA_BALANCED=${ALPHA_BALANCED}: fixed alpha for balanced workload."
echo "[partition_selector] ALPHA_SKEW=${ALPHA_SKEW}: fixed alpha for skew workload."

for req in "${BALANCED_QUERY_DIR}/queries.bin" "${BALANCED_QUERY_DIR}/gt_topk.bin" "${SKEW_QUERY_DIR}/queries.bin" "${SKEW_QUERY_DIR}/gt_topk.bin"; do
  if [[ ! -f "$req" ]]; then
    echo "missing required file: $req"
    exit 1
  fi
done

if [[ ! -x bin/harmony_pipeline_cpp ]]; then
  echo "building bin/harmony_pipeline_cpp"
  g++ -std=c++17 -O2 -pthread src/harmony_pipeline.cpp -o bin/harmony_pipeline_cpp
fi

run_eval() {
  local workload="$1"
  local query_dir="$2"
  local alpha_value="$3"
  local out_dir="${OUTPUT_ROOT}/${workload}_eval"

  mkdir -p "${out_dir}"
  ln -sf "$(realpath "${query_dir}/queries.bin")" "${out_dir}/queries.bin"
  ln -sf "$(realpath "${query_dir}/gt_topk.bin")" "${out_dir}/gt_topk.bin"

  local cmd=(
    bin/harmony_pipeline_cpp evaluate
    --dataset-dir "${DATASET_DIR}"
    --output-dir "${out_dir}"
    --topk "${TOPK}"
    --nq 1
    --seed "${SEED}"
    --num-workers "${NUM_WORKERS}"
    --alpha "${alpha_value}"
    --comm-weight "${COMM_WEIGHT}"
    --prewarm-size "${PREWARM_SIZE}"
    --nprobe "${NPROBE}"
    --plans
  )

  for p in ${PLANS}; do
    cmd+=("$p")
  done
  if [[ "${ENABLE_PRUNING}" == "1" ]]; then
    cmd+=(--enable-pruning)
  fi

  echo "[eval] workload=${workload} alpha=${alpha_value} out=${out_dir}"
  "${cmd[@]}"
}

run_eval balanced "${BALANCED_QUERY_DIR}" "${ALPHA_BALANCED}"
run_eval skew "${SKEW_QUERY_DIR}" "${ALPHA_SKEW}"

BAL_CSV="${OUTPUT_ROOT}/balanced_eval/plan_results.csv"
SKEW_CSV="${OUTPUT_ROOT}/skew_eval/plan_results.csv"
COMBINED_CSV="${OUTPUT_ROOT}/combined_plan_scores.csv"
SELECTED_DIR="${OUTPUT_ROOT}/selected_config"
mkdir -p "${SELECTED_DIR}"

python3 - <<'PY' "${BAL_CSV}" "${SKEW_CSV}" "${COMBINED_CSV}" "${SELECTED_DIR}/best_plan.json" "${SELECTED_DIR}/best_plan_combined.json" "${ALPHA_BALANCED}" "${ALPHA_SKEW}"
import csv
import json
import sys
from pathlib import Path

bal_csv = Path(sys.argv[1])
skew_csv = Path(sys.argv[2])
out_csv = Path(sys.argv[3])
out_best = Path(sys.argv[4])
out_best_full = Path(sys.argv[5])
alpha_balanced = float(sys.argv[6])
alpha_skew = float(sys.argv[7])

def read_rows(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

bal = {r["plan"]: r for r in read_rows(bal_csv)}
skw = {r["plan"]: r for r in read_rows(skew_csv)}
common = sorted(set(bal) & set(skw))
if not common:
    raise SystemExit("no common plans found between balanced and skew evaluations")

rows = []
for plan in common:
    b = bal[plan]
    s = skw[plan]
    b_cost = float(b["total_cost"])
    s_cost = float(s["total_cost"])
    combined = b_cost + s_cost
    rows.append({
        "plan": plan,
        "dim_parts": int(b["dim_parts"]),
        "vec_parts": int(b["vec_parts"]),
        "alpha_balanced": alpha_balanced,
        "alpha_skew": alpha_skew,
        "alpha_used": (alpha_balanced + alpha_skew) / 2.0,
        "alpha_profile": "two_alpha_balanced_skew_fixed",
        "balanced_total_cost": b_cost,
        "skew_total_cost": s_cost,
        "combined_total_cost": combined,
        "balanced_qps": float(b["qps"]),
        "skew_qps": float(s["qps"]),
        "balanced_recall_at_10": float(b["recall_at_10"]),
        "skew_recall_at_10": float(s["recall_at_10"]),
        "balanced_imbalance": float(b["imbalance"]),
        "skew_imbalance": float(s["imbalance"]),
    })

rows.sort(key=lambda r: r["combined_total_cost"])
best = rows[0]

with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

best_plan = {
    "plan": best["plan"],
    "dim_parts": best["dim_parts"],
    "vec_parts": best["vec_parts"],
    "alpha_used": best["alpha_used"],
    "alpha_profile": best["alpha_profile"],
    "alpha_balanced": best["alpha_balanced"],
    "alpha_skew": best["alpha_skew"],
}

with out_best.open("w", encoding="utf-8") as f:
    json.dump(best_plan, f, indent=2)

best_full = dict(best_plan)
best_full.update({
    "selection_policy": "minimize balanced_total_cost + skew_total_cost",
    "balanced_total_cost": best["balanced_total_cost"],
    "skew_total_cost": best["skew_total_cost"],
    "combined_total_cost": best["combined_total_cost"],
})
with out_best_full.open("w", encoding="utf-8") as f:
    json.dump(best_full, f, indent=2)

print(f"selection done: best plan={best['plan']} combined_total_cost={best['combined_total_cost']:.6f}")
PY

echo "saved: ${COMBINED_CSV}"
echo "saved: ${SELECTED_DIR}/best_plan.json"
echo "saved: ${SELECTED_DIR}/best_plan_combined.json"
