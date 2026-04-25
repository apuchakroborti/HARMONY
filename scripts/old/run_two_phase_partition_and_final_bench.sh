#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k}"
DATASET_NAME="${DATASET_NAME:-cifar60k}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PLANS="${PLANS:-8x1 4x2 2x4 1x8}"
SEED="${SEED:-42}"
NPROBE_LIST="${NPROBE_LIST:-1 2 4 8}"
ENABLE_PRUNING="${ENABLE_PRUNING:-0}"
ALPHA="${ALPHA:-1e-5}"
COMM_WEIGHT="${COMM_WEIGHT:-1.0}"
PREWARM_SIZE="${PREWARM_SIZE:-256}"

# Phase 1 (partition selection)
SEL_NQ_BALANCED="${SEL_NQ_BALANCED:-1000}"
SEL_NQ_SKEW="${SEL_NQ_SKEW:-1000}"
SEL_TOPK="${SEL_TOPK:-10}"
SEL_SKEW_MODE="${SEL_SKEW_MODE:-vec_part_hot}"
SEL_SKEW_RATIO="${SEL_SKEW_RATIO:-0.90}"
SEL_HOT_VEC_PART="${SEL_HOT_VEC_PART:--1}"

# Phase 2 (final test)
FINAL_NQ_BALANCED="${FINAL_NQ_BALANCED:-500}"
FINAL_NQ_SKEW="${FINAL_NQ_SKEW:-500}"
FINAL_TOPK_BALANCED="${FINAL_TOPK_BALANCED:-10}"
FINAL_TOPK_SKEW="${FINAL_TOPK_SKEW:-100}"
FINAL_SKEW_MODE="${FINAL_SKEW_MODE:-vec_part_hot}"
FINAL_SKEW_RATIO="${FINAL_SKEW_RATIO:-0.90}"
FINAL_HOT_VEC_PART="${FINAL_HOT_VEC_PART:--1}"

BIN_DIR="${BIN_DIR:-bin}"
BIN_PATH="${BIN_DIR}/harmony_pipeline_cpp"
ROOT_OUT="${ROOT_OUT:-outputs/final_benchmark}"
PHASE1_OUT="${PHASE1_OUT:-${ROOT_OUT}/phase1_selection}"
PHASE2_OUT="${PHASE2_OUT:-${ROOT_OUT}/phase2_final}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${BIN_DIR}" "${PHASE1_OUT}" "${PHASE2_OUT}" "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/two_phase_benchmark_dataset${DATASET_NAME}_seed${SEED}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[two_phase_benchmark] log: ${LOG_FILE}"
echo "[1/8] build C++ binary"
g++ -std=c++17 -O2 -pthread src/harmony_pipeline.cpp -o "${BIN_PATH}"

echo "[2/8] phase-1 prepare: balanced=${SEL_NQ_BALANCED}, skew=${SEL_NQ_SKEW}"
DATASET_DIR="${DATASET_DIR}" \
OUTPUT_INITIAL="${PHASE1_OUT}/initial" \
OUTPUT_SKEW_ROOT="${PHASE1_OUT}/skewset" \
NQ_INITIAL="${SEL_NQ_BALANCED}" \
NQ_SKEW="${SEL_NQ_SKEW}" \
TOPK="${SEL_TOPK}" \
SEED="${SEED}" \
NUM_WORKERS="${NUM_WORKERS}" \
SKEW_MODE="${SEL_SKEW_MODE}" \
SKEW_RATIO="${SEL_SKEW_RATIO}" \
HOT_VEC_PART="${SEL_HOT_VEC_PART}" \
VEC_PARTS_REF="${NUM_WORKERS}" \
bash scripts/query_get_preparing.sh

echo "[3/8] phase-1 evaluate plans on balanced+skew"
DATASET_DIR="${DATASET_DIR}" \
OUTPUT_INITIAL="${PHASE1_OUT}/initial" \
OUTPUT_SKEW_ROOT="${PHASE1_OUT}/skewset" \
TOPK="${SEL_TOPK}" \
SEED="${SEED}" \
NUM_WORKERS="${NUM_WORKERS}" \
PLANS="${PLANS}" \
ALPHA="${ALPHA}" \
COMM_WEIGHT="${COMM_WEIGHT}" \
PREWARM_SIZE="${PREWARM_SIZE}" \
NPROBE="${NUM_WORKERS}" \
ENABLE_PRUNING="${ENABLE_PRUNING}" \
bash scripts/evaluate_partion_plan_cost_model.sh

echo "[4/8] choose final plan based on both balanced+skew results"
python3 - << PY
import csv, json
from pathlib import Path

bal = Path("${PHASE1_OUT}/skewset/balanced/plan_results.csv")
skw = Path("${PHASE1_OUT}/skewset/skew/plan_results.csv")
out = Path("${PHASE1_OUT}/selected_plan_from_two_results.json")

def read(path):
    with path.open("r", encoding="utf-8") as f:
        return {r["plan"]: r for r in csv.DictReader(f)}

b = read(bal)
s = read(skw)
common = sorted(set(b) & set(s))
if not common:
    raise RuntimeError("no common plans between balanced and skew results")

best = None
for p in common:
    bc = float(b[p]["total_cost"])
    sc = float(s[p]["total_cost"])
    score = 0.5 * bc + 0.5 * sc
    if best is None or score < best["score"]:
        best = {
            "plan": p,
            "score": score,
            "balanced_total_cost": bc,
            "skew_total_cost": sc,
            "dim_parts": int(b[p]["dim_parts"]),
            "vec_parts": int(b[p]["vec_parts"]),
        }

out.write_text(json.dumps(best, indent=2), encoding="utf-8")
print(f"selected plan: {best}")
PY

SELECTED_PLAN_JSON="${PHASE1_OUT}/selected_plan_from_two_results.json"
SELECTED_PLAN_TOKEN="$(python3 - << PY
import json
from pathlib import Path
j = json.loads(Path("${SELECTED_PLAN_JSON}").read_text())
print(f"{j['dim_parts']}x{j['vec_parts']}")
PY
)"

echo "[5/8] phase-2 prepare final balanced=${FINAL_NQ_BALANCED}, skew=${FINAL_NQ_SKEW}"
# balanced final queries
"${BIN_PATH}" prepare \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${PHASE2_OUT}/balanced" \
  --nq "${FINAL_NQ_BALANCED}" \
  --topk "${FINAL_TOPK_BALANCED}" \
  --seed "${SEED}"

# skew final queries (topk=100 target)
python3 scripts/create_skew_workload.py \
  --dataset-dir "${DATASET_DIR}" \
  --output-root "${PHASE2_OUT}/skewset" \
  --nq "${FINAL_NQ_SKEW}" \
  --topk "${FINAL_TOPK_SKEW}" \
  --seed "${SEED}" \
  --vec-parts-ref "${NUM_WORKERS}" \
  --skew-mode "${FINAL_SKEW_MODE}" \
  --skew-ratio "${FINAL_SKEW_RATIO}" \
  --hot-vec-part "${FINAL_HOT_VEC_PART}"

mkdir -p "${PHASE2_OUT}/skew"
cp "${PHASE2_OUT}/skewset/skew/queries.bin" "${PHASE2_OUT}/skew/queries.bin"
cp "${PHASE2_OUT}/skewset/skew/gt_topk.bin" "${PHASE2_OUT}/skew/gt_topk.bin"
cp "${PHASE2_OUT}/skewset/skew/query_ids.txt" "${PHASE2_OUT}/skew/query_ids.txt"

echo "[6/8] sweep nprobe for balanced final (TopK=${FINAL_TOPK_BALANCED})"
python3 - << PY
import json
from pathlib import Path
sel = json.loads(Path("${SELECTED_PLAN_JSON}").read_text())
Path("${PHASE2_OUT}/balanced/best_plan.json").write_text(json.dumps({
  "plan": sel["plan"],
  "dim_parts": sel["dim_parts"],
  "vec_parts": sel["vec_parts"],
  "alpha_used": ${ALPHA},
  "alpha_profile": "fixed"
}, indent=2), encoding="utf-8")
PY

BAL_CSV="${PHASE2_OUT}/balanced_qps_recall_topk${FINAL_TOPK_BALANCED}.csv"
echo "dataset,nq,topk,plan,nprobe,qps,recall_at_k,total_cost,total_comp,total_comm,imbalance" > "${BAL_CSV}"
for NP in ${NPROBE_LIST}; do
  "${BIN_PATH}" final \
    --dataset-dir "${DATASET_DIR}" \
    --output-dir "${PHASE2_OUT}/balanced" \
    --topk "${FINAL_TOPK_BALANCED}" \
    --seed "${SEED}" \
    --alpha "${ALPHA}" \
    --comm-weight "${COMM_WEIGHT}" \
    --prewarm-size "${PREWARM_SIZE}" \
    --nprobe "${NP}" \
    $([[ "${ENABLE_PRUNING}" == "1" ]] && echo "--enable-pruning")

  python3 - << PY
import json
from pathlib import Path
m = json.loads(Path("${PHASE2_OUT}/balanced/final_metrics.json").read_text())
with Path("${BAL_CSV}").open("a", encoding="utf-8") as f:
    f.write(",".join([
        "${DATASET_NAME}", "${FINAL_NQ_BALANCED}", "${FINAL_TOPK_BALANCED}", m["plan"], "${NP}",
        str(m["qps"]), str(m["recall_at_10"]), str(m["total_cost"]), str(m["total_comp"]),
        str(m["total_comm"]), str(m["imbalance"])
    ]) + "\\n")
PY
done

echo "[7/8] sweep nprobe for skew final (TopK=${FINAL_TOPK_SKEW})"
python3 - << PY
import json
from pathlib import Path
sel = json.loads(Path("${SELECTED_PLAN_JSON}").read_text())
Path("${PHASE2_OUT}/skew/best_plan.json").write_text(json.dumps({
  "plan": sel["plan"],
  "dim_parts": sel["dim_parts"],
  "vec_parts": sel["vec_parts"],
  "alpha_used": ${ALPHA},
  "alpha_profile": "fixed"
}, indent=2), encoding="utf-8")
PY

SKW_CSV="${PHASE2_OUT}/skew_qps_recall_topk${FINAL_TOPK_SKEW}.csv"
echo "dataset,nq,topk,plan,nprobe,qps,recall_at_k,total_cost,total_comp,total_comm,imbalance" > "${SKW_CSV}"
for NP in ${NPROBE_LIST}; do
  "${BIN_PATH}" final \
    --dataset-dir "${DATASET_DIR}" \
    --output-dir "${PHASE2_OUT}/skew" \
    --topk "${FINAL_TOPK_SKEW}" \
    --seed "${SEED}" \
    --alpha "${ALPHA}" \
    --comm-weight "${COMM_WEIGHT}" \
    --prewarm-size "${PREWARM_SIZE}" \
    --nprobe "${NP}" \
    $([[ "${ENABLE_PRUNING}" == "1" ]] && echo "--enable-pruning")

  python3 - << PY
import json
from pathlib import Path
m = json.loads(Path("${PHASE2_OUT}/skew/final_metrics.json").read_text())
with Path("${SKW_CSV}").open("a", encoding="utf-8") as f:
    f.write(",".join([
        "${DATASET_NAME}", "${FINAL_NQ_SKEW}", "${FINAL_TOPK_SKEW}", m["plan"], "${NP}",
        str(m["qps"]), str(m["recall_at_10"]), str(m["total_cost"]), str(m["total_comp"]),
        str(m["total_comm"]), str(m["imbalance"])
    ]) + "\\n")
PY
done

echo "[8/8] plot two QPS-vs-Recall graphs"
MPLCONFIGDIR=/tmp/mpl python3 scripts/plot_qps_recall_curves.py \
  --balanced-csv "${BAL_CSV}" \
  --skew-csv "${SKW_CSV}" \
  --out-dir "${PHASE2_OUT}/plots"

echo "Done"
echo "selected plan json: ${SELECTED_PLAN_JSON}"
echo "balanced curve csv: ${BAL_CSV}"
echo "skew curve csv: ${SKW_CSV}"
echo "plots: ${PHASE2_OUT}/plots"
