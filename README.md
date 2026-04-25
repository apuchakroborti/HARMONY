# Harmony Single-Machine Distributed ANNS Simulation
# Final plot generation
```bash
python3 scripts/plot_merged_cost_imbalance_comparison.py 
python3 scripts/plot_quantized_error_bound_comparison.py
bash scripts/plot_residual_exact_storage_comparison.sh
```

## Final Flow Base 
```bash
bash scripts/query_generation.sh
bash scripts/partition_plan_selector_based_on_cost_model.sh
bash scripts/final_evaluation_test.sh
bash scripts/plot_final_evaluation.sh

# for the residual only
bash scripts/run_residual_exact_final_evaluation.sh

# for the quantized residuals
bash scripts/run_quantized_residual_pipeline.sh
```




## Preprocessing Command (Run First)

```bash
# Build C++ pipeline binary
g++ -std=c++17 -O2 -pthread src/harmony_pipeline.cpp -o bin/harmony_pipeline_cpp

# Preprocess data only (prepare stage)
bin/harmony_pipeline_cpp prepare \
  --dataset-dir /home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k \
  --output-dir outputs/harmony_cpp \
  --nq 20 \
  --topk 10 \
  --seed 42
```

## Skew Data Preparation (Before Skew Experiment)

```bash
# Generate balanced + skew query workloads
python3 scripts/create_skew_workload.py \
  --dataset-dir /home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k \
  --output-root outputs/harmony_skew \
  --nq 80 \
  --topk 10 \
  --seed 42 \
  --vec-parts-ref 6 \
  --skew-ratio 0.85 \
  --hot-vec-part -1
```

## Quick Run Commands (Top to Bottom)

```bash
# 1) Query/data preparation
bash scripts/query_get_preparing.sh

# 2) Evaluate partition plans + cost model
bash scripts/evaluate_partion_plan_cost_model.sh

# 3) Execute initial + skew queries (fixed vs adaptive), and generate plots
bash scripts/initial_and_skey_query_executing.sh

# 4) Or run all three in one command
bash scripts/run_harmony_step_by_step.sh

# 5) Balanced nprobe sweep (QPS/Recall vs nprobe)
NQ=100 TOPK=10 NPROBE_LIST="1 2 4 8" NUM_WORKERS=8 PLANS="8x1 4x2 2x4 1x8" bash scripts/run_qps_recall_nprobe_balanced.sh

```

## Project Summary

This project simulates a distributed Harmony-style ANN pipeline on a **single machine** with:
- **1 client node**
- **6 worker nodes**
- queue-based node-to-node processing
- vector/dimension partition plans
- cost-model-based plan selection

It uses CIFAR60K data from:
`/home/achakroborti1/ann-benchmark/forked_RaBitQ/RaBitQ/data/cifar60k`

## Main Implementation

- C++ engine: `src/harmony_pipeline.cpp`
- Step-by-step C++ runner: `scripts/run_harmony_step_by_step_cpp.sh`
- Skew experiment runner: `scripts/run_harmony_skew_experiment.sh`
- Optional Python helpers: `scripts/run_harmony_pipeline.py`, `scripts/create_skew_workload.py`, `scripts/plot_skew_experiment.py`

## Workflow Stages

1. **prepare**: load dataset, sample `NQ` queries, compute/store ground truth top-k.
2. **evaluate**: test partition plans (for 6 workers), compute computation cost, communication cost, imbalance, total cost.
3. **final**: execute best plan and report QPS + recall@10.

## Outputs

### Main C++ workflow
`outputs/harmony_cpp/`
- `prepare_meta.json`
- `plan_results.csv`
- `best_plan.json`
- `final_metrics.json`
- `node_load_*.csv` and `node_load_*.json`

### Skew experiment
`outputs/harmony_skew/`
- `balanced/plan_results.csv`
- `skew/plan_results.csv`
- `skew/node_load_*.csv`
- `fixed_vs_adaptive_skew.csv`
- `plots/cost_imbalance_by_plan.png`
- `plots/node_load_fixed_vs_adaptive.png`
- `plots/fixed_vs_adaptive_metrics.png`

## Notes

- `scripts/run_harmony_step_by_step_cpp.sh` skips `prepare` automatically if prepared files already exist and `NQ` is unchanged.
- Set env vars (`NQ`, `TOPK`, `SEED`, `PLANS`, `FIXED_PLAN`, etc.) to customize experiments.
