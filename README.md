# Harmony Single-Machine Distributed ANNS Simulation

This repository contains the current Harmony-inspired distributed ANN workflow used for skew-resilient network flow analytics experiments. The implementation simulates a distributed system on a single machine using multithreading:

- one main thread acts as the coordinator/client
- worker threads act as logical nodes
- vector and dimension partitioning are combined using Harmony-style plans
- balanced and skewed workloads are evaluated side by side
- full-precision, residual-exact, and quantized-residual pipelines are compared

## Main Implementation

Core C++ pipelines:

- `src/harmony_pipeline.cpp`
- `src/harmony_residual_exact_pipeline.cpp`
- `src/harmony_residual_quantized_pipeline.cpp`

Key workflow scripts:

- `scripts/query_generation.sh`
- `scripts/partition_plan_selector_based_on_cost_model.sh`
- `scripts/final_evaluation_test.sh`
- `scripts/run_residual_exact_final_evaluation.sh`
- `scripts/run_quantized_residual_pipeline.sh`
- `scripts/plot_final_evaluation.sh`
- `scripts/plot_residual_exact_final_evaluation.sh`
- `scripts/plot_quantized_residual_final_evaluation.sh`
- `scripts/plot_merged_final_evaluation_comparison.sh`

## Dataset

The current workflow expects an ANN dataset directory in `.fvecs` / `.ivecs` form. A recommended local layout is:

```bash
data/
└── cifar60k/
    ├── cifar60k_base.fvecs
    ├── cifar60k_query.fvecs
    ├── cifar60k_groundtruth.ivecs
    ├── cifar60k_centroid_128.fvecs
    └── cifar60k_cluster_id_128.ivecs
```

Current starting point in this repository:

```bash
data/cifar60k/cifar60k_base.fvecs
```

The root-level C++ pipeline reads these precomputed files directly. In other words, dataset preparation is a prerequisite for the current workflow.

Required files:

- `cifar60k_base.fvecs`: base vectors searched by the system
- `cifar60k_query.fvecs`: query vectors used for evaluation
- `cifar60k_centroid_128.fvecs`: K-Means centroids used for vector partition routing
- `cifar60k_cluster_id_128.ivecs`: cluster assignment for each base vector

### How to Prepare the Dataset

1. Place the base vectors at:
   `data/cifar60k/cifar60k_base.fvecs`
2. Create the missing companion files:
   `cifar60k_query.fvecs`, `cifar60k_groundtruth.ivecs`, `cifar60k_centroid_128.fvecs`, and `cifar60k_cluster_id_128.ivecs`
3. Use the artifact generator in this repository:

```bash
python3 scripts/prepare_cifar60k_artifacts.py \
  --base-fvecs data/cifar60k/cifar60k_base.fvecs \
  --query-fvecs path/to/cifar60k_query.fvecs \
  --output-dir data/cifar60k
```

4. If a query file is not already available, provide a single source `.fvecs` file and let the script split it into base and query vectors:

```bash
python3 scripts/prepare_cifar60k_artifacts.py \
  --input-fvecs path/to/full_dataset.fvecs \
  --query-count 1000 \
  --output-dir data/cifar60k
```

5. The generator script will write:

- `data/cifar60k/cifar60k_base.fvecs`
- `data/cifar60k/cifar60k_query.fvecs`
- `data/cifar60k/cifar60k_groundtruth.ivecs`
- `data/cifar60k/cifar60k_centroid_128.fvecs`
- `data/cifar60k/cifar60k_cluster_id_128.ivecs`

6. After those files exist, the main workflow can generate workload-specific `gt_topk.bin` files during `scripts/query_generation.sh`.

### What the Current Repository Uses These Files For

- the base vectors are the main search database
- the query vectors are used to generate balanced and skewed workloads
- the centroids are used for query routing and vector partition selection
- the cluster-id file maps each base vector to its centroid for partition construction
- workload-specific `gt_topk.bin` files are used for recall evaluation in the current scripted flow

### Important Note

The current root-level workflow assumes these files already exist under the dataset directory. The repository includes the runtime pipeline that consumes them, but not a dedicated root-level script that fully regenerates all CIFAR60K `.fvecs` / `.ivecs` artifacts from raw source data. If your dataset lives somewhere else, override `DATASET_DIR` before running the pipeline.

## Environment

The workflow uses:

- `g++` with C++17 support
- `python3`
- `bash`
- Python plotting libraries such as `matplotlib`

Set the dataset location once at the beginning:

```bash
export DATASET_DIR=data/cifar60k
```

If your current starting file is already:

```bash
data/cifar60k/cifar60k_base.fvecs
```

then the next preparation step is to generate or supply the corresponding query, ground-truth, centroid, and cluster-id files before running the workflow below.

## End-to-End Workflow

## Step 0: Prepare Dataset Artifacts

If only `data/cifar60k/cifar60k_base.fvecs` is present, complete the artifact set first.

Case 1: you already have a query file:

```bash
python3 scripts/prepare_cifar60k_artifacts.py \
  --base-fvecs data/cifar60k/cifar60k_base.fvecs \
  --query-fvecs path/to/cifar60k_query.fvecs \
  --output-dir data/cifar60k
```

Case 2: you have one source `.fvecs` file and want this repo to split it:

```bash
python3 scripts/prepare_cifar60k_artifacts.py \
  --input-fvecs path/to/full_dataset.fvecs \
  --query-count 1000 \
  --output-dir data/cifar60k
```

After this step, verify these files exist:

- `data/cifar60k/cifar60k_base.fvecs`
- `data/cifar60k/cifar60k_query.fvecs`
- `data/cifar60k/cifar60k_groundtruth.ivecs`
- `data/cifar60k/cifar60k_centroid_128.fvecs`
- `data/cifar60k/cifar60k_cluster_id_128.ivecs`

## Step 1: Generate Balanced and Skewed Query Sets

This creates the balanced and skewed query workloads used later for plan selection and final evaluation.

```bash
bash scripts/query_generation.sh
```

Main outputs:

- `outputs/workflow/final_queries/balanced/queries.bin`
- `outputs/workflow/final_queries/balanced/gt_topk.bin`
- `outputs/workflow/final_queries/skew/queries.bin`
- `outputs/workflow/final_queries/skew/gt_topk.bin`

Example with overrides:

```bash
NQ=500 TOPK=100 SEED=42 NUM_WORKERS=8 SKEW_RATIO=0.90 bash scripts/query_generation.sh
```

## Step 2: Select the Best Partition Plan

This evaluates candidate plans such as `8x1`, `4x2`, `2x4`, and `1x8` on both balanced and skewed workloads, then selects the best plan using the combined cost model.

```bash
BALANCED_QUERY_DIR=outputs/workflow/final_queries/balanced \
SKEW_QUERY_DIR=outputs/workflow/final_queries/skew \
bash scripts/partition_plan_selector_based_on_cost_model.sh
```

Main outputs:

- `outputs/workflow/partition_selection/balanced_eval/plan_results.csv`
- `outputs/workflow/partition_selection/skew_eval/plan_results.csv`
- `outputs/workflow/partition_selection/combined_plan_scores.csv`
- `outputs/workflow/partition_selection/selected_config/best_plan.json`

Example with overrides:

```bash
PLANS="8x1 4x2 2x4 1x8" NPROBE=64 NUM_WORKERS=8 TOPK=100 bash scripts/partition_plan_selector_based_on_cost_model.sh
```

## Step 3: Run the Full-Precision Final Evaluation

This runs the selected best plan across a range of `nprobe` values on balanced and skewed workloads using the main Harmony pipeline.

Run it twice so both `pruning_off` and `pruning_on` outputs exist for later plotting:

```bash
BALANCED_QUERY_DIR=outputs/workflow/final_queries/balanced \
SKEW_QUERY_DIR=outputs/workflow/final_queries/skew \
SELECTED_PLAN_JSON=outputs/workflow/partition_selection/selected_config/best_plan.json \
ENABLE_PRUNING=0 bash scripts/final_evaluation_test.sh

BALANCED_QUERY_DIR=outputs/workflow/final_queries/balanced \
SKEW_QUERY_DIR=outputs/workflow/final_queries/skew \
SELECTED_PLAN_JSON=outputs/workflow/partition_selection/selected_config/best_plan.json \
ENABLE_PRUNING=1 bash scripts/final_evaluation_test.sh
```

Main outputs:

- `outputs/workflow/final_evaluation/pruning_on/final_eval_results_pruning_on.csv`
- `outputs/workflow/final_evaluation/pruning_off/final_eval_results_pruning_off.csv`
- run-specific metrics under `outputs/workflow/final_evaluation/.../runs/`

Example:

```bash
NPROBE_LIST="2 4 8 16 32 64 100" ENABLE_PRUNING=0 bash scripts/final_evaluation_test.sh
NPROBE_LIST="2 4 8 16 32 64 100" ENABLE_PRUNING=1 bash scripts/final_evaluation_test.sh
```

## Step 4: Run the Residual-Exact Evaluation

This evaluates the residual-based representation while storing the residual values in exact or fp16-style form.

```bash
BALANCED_QUERY_DIR=outputs/workflow/final_queries/balanced \
SKEW_QUERY_DIR=outputs/workflow/final_queries/skew \
SELECTED_PLAN_JSON=outputs/workflow/partition_selection/selected_config/best_plan.json \
bash scripts/run_residual_exact_final_evaluation.sh
```

Main outputs:

- `outputs/workflow/residual_exact_final_evaluation/pruning_on/residual_final_eval_results_pruning_on.csv`
- `outputs/workflow/residual_exact_final_evaluation/pruning_off/residual_final_eval_results_pruning_off.csv`

## Step 5: Run the Quantized Residual Evaluation

This evaluates the quantized residual pipeline for one or more error bounds.

```bash
BALANCED_QUERY_DIR=outputs/workflow/final_queries/balanced \
SKEW_QUERY_DIR=outputs/workflow/final_queries/skew \
SELECTED_PLAN_JSON=outputs/workflow/partition_selection/selected_config/best_plan.json \
bash scripts/run_quantized_residual_pipeline.sh
```

Main outputs are written under:

```bash
outputs/workflow/quantized_residual_final_evaluation/
```

Example:

```bash
ERROR_BOUNDS="0.05 0.001 0.0001" \
PRUNING_MODES="0 1" \
DB_KEEP_RATIO=0.9999 \
bash scripts/run_quantized_residual_pipeline.sh
```

## Step 6: Generate Full-Precision Plots

This step expects both `pruning_off` and `pruning_on` CSV files from Step 3.

```bash
bash scripts/plot_final_evaluation.sh
```

Outputs:

- `outputs/workflow/final_evaluation/plots/`

These are used for plots such as throughput, P99 latency, and load imbalance.

## Step 7: Generate Residual-Exact Plots

```bash
bash scripts/plot_residual_exact_final_evaluation.sh
bash scripts/plot_residual_exact_storage_comparison.sh
```

Outputs:

- `outputs/workflow/residual_exact_final_evaluation/plots/`

## Step 8: Generate Quantized Residual Plots

By default, the quantized plotting script reads the `eb_0p001` output directory. Override `ERROR_BOUND_TAG` if you want to plot a different quantization setting.

```bash
bash scripts/plot_quantized_residual_final_evaluation.sh
python3 scripts/plot_quantized_error_bound_comparison.py
```

Outputs:

- `outputs/workflow/quantized_residual_final_evaluation/plots/`

These plots capture QPS-vs-recall behavior and error-bound sensitivity.

## Step 9: Generate Final Merged Plots

This step merges the evaluation results across full precision, residual-exact, and quantized residual methods.

This step also expects both full-precision base CSVs from Step 3.

The storage comparison script defaults to the quantized `eb_0p001` results. Override `--quantized-results-csv` if you want a different error bound in the final comparison.

```bash
bash scripts/plot_merged_final_evaluation_comparison.sh
python3 scripts/plot_storage_comparison_all_methods.py
```

Main outputs:

- `outputs/workflow/final_evaluation/plots/merged_qps_vs_recall_all_conditions.png`
- `outputs/workflow/final_evaluation/plots/storage_comparison_all_methods.png`

## Minimal Complete Run

If you want the shortest end-to-end run from query generation to final plots, use this order:

```bash
bash scripts/query_generation.sh
bash scripts/partition_plan_selector_based_on_cost_model.sh
ENABLE_PRUNING=0 bash scripts/final_evaluation_test.sh
ENABLE_PRUNING=1 bash scripts/final_evaluation_test.sh
bash scripts/run_residual_exact_final_evaluation.sh
bash scripts/run_quantized_residual_pipeline.sh
bash scripts/plot_final_evaluation.sh
bash scripts/plot_residual_exact_final_evaluation.sh
bash scripts/plot_residual_exact_storage_comparison.sh
bash scripts/plot_quantized_residual_final_evaluation.sh
python3 scripts/plot_quantized_error_bound_comparison.py
bash scripts/plot_merged_final_evaluation_comparison.sh
python3 scripts/plot_storage_comparison_all_methods.py
```

## Output Structure

Important directories:

```bash
bin/
logs/
outputs/workflow/final_queries/
outputs/workflow/partition_selection/
outputs/workflow/final_evaluation/
outputs/workflow/residual_exact_final_evaluation/
outputs/workflow/quantized_residual_final_evaluation/
```



## Related Project Folder

The project folder [Using-Harmony-for-Skew-Resilient-Network-Flow-Analytics](/home/achakroborti1/ann-benchmark/harmony/Using-Harmony-for-Skew-Resilient-Network-Flow-Analytics) contains project artifacts and its original [Readme.txt](/home/achakroborti1/ann-benchmark/harmony/Using-Harmony-for-Skew-Resilient-Network-Flow-Analytics/Readme.txt).

From its `Readme.txt` and code, that directory captures the networking-oriented side of the project:

- adaptation of Harmony ideas to real-time network flow analytics
- use of the CIC-IDS2017 intrusion-detection dataset
- preprocessing of raw network-flow CSV files into vector embeddings
- evaluation of vector baseline, dimension baseline, hybrid Harmony-style execution, and adaptive Harmony pipeline variants

In particular, the networking dataset workflow there is centered on CIC-IDS2017. The preprocessing script [preprocess_cicids2017.py](/home/achakroborti1/ann-benchmark/harmony/Using-Harmony-for-Skew-Resilient-Network-Flow-Analytics/New_scripts/preprocess_cicids2017.py) shows that the earlier networking prototype:

- reads all CIC-IDS2017 CSV files
- cleans metadata and identifier columns
- keeps numeric flow features
- standardizes features
- applies PCA for dimensionality reduction
- L2-normalizes the resulting vectors
- creates base/query splits plus uniform and skewed query workloads

The orchestration script [Run_all.py](/home/achakroborti1/ann-benchmark/harmony/Using-Harmony-for-Skew-Resilient-Network-Flow-Analytics/New_scripts/Run_all.py) shows that this earlier project folder focuses on:

- networking-specific evaluation on processed CIC-IDS2017 vectors
- Python implementations of vector, dimension, fixed-Harmony, and adaptive-Harmony pipelines
- reporting latency, throughput, load imbalance, and recall
- generating plots such as throughput, P99 latency, imbalance, recall, and imbalance-vs-latency

Repository organization:

- the current root-level `src/` and `scripts/` directories contain the main C++ single-machine distributed simulation workflow described below
- the `Using-Harmony-for-Skew-Resilient-Network-Flow-Analytics` folder contains the earlier networking-focused Harmony adaptation, dataset preprocessing, Python baselines, and project artifacts

Harmony-specific report material in the current root directory can also be found in:

- [HARMONY.pdf](/home/achakroborti1/ann-benchmark/harmony/HARMONY.pdf)
- [HARMONY_ A Scalable Distributed Vector Database.txt](/home/achakroborti1/ann-benchmark/harmony/HARMONY_%20A%20Scalable%20Distributed%20Vector%20Database.txt)
- [harmony_algorithm_1.txt](/home/achakroborti1/ann-benchmark/harmony/harmony_algorithm_1.txt)


## Notes

- This is a logical distributed simulation on a single machine, not a multi-machine deployment.
- Each worker thread acts as a node in the distributed execution model.
- Plan selection is based on both balanced and skewed workloads.
- The quantized pipeline supports multiple error bounds in one run.
- The project folder [Using-Harmony-for-Skew-Resilient-Network-Flow-Analytics](/home/achakroborti1/ann-benchmark/harmony/Using-Harmony-for-Skew-Resilient-Network-Flow-Analytics) remains part of the repo and can be referenced for project-specific artifacts, while this parent README is the main workflow guide.
