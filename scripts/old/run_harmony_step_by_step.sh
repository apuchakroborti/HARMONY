#!/usr/bin/env bash
set -euo pipefail

echo "[1/3] query_get_preparing"
bash scripts/query_get_preparing.sh

echo "[2/3] evaluate_partion_plan_cost_model"
bash scripts/evaluate_partion_plan_cost_model.sh

echo "[3/3] initial_and_skey_query_executing"
bash scripts/initial_and_skey_query_executing.sh

echo "Done. Logs are in ./logs"
