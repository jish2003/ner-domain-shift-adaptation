#!/bin/bash
#SBATCH --job-name=jishan_pilot
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/jishan_%x_%j.out
set -uo pipefail
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 5 > logs/jishan_pilot_gpumem.csv &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

echo "=== timing: entity_rich bc5cdr 10 42 ==="
python src/run_selection_jishan.py --domain bc5cdr --strategy entity_rich --budgets 10 --seeds 42
echo "=== timing: entity_rich fin 10 42 ==="
python src/run_selection_jishan.py --domain fin --strategy entity_rich --budgets 10 --seeds 42

echo "=== smoke: uncertainty ==="
python src/selection_jishan.py --domain bc5cdr --strategy uncertainty --limit 300 --budgets 10 --seeds 42 --out-root results/jishan_smoke || echo "SMOKE_UNCERTAINTY_FAILED"
echo "=== smoke: diverse (model embeddings) ==="
python src/selection_jishan.py --domain bc5cdr --strategy diverse --limit 300 --budgets 10 --seeds 42 --out-root results/jishan_smoke || echo "SMOKE_DIVERSE_FAILED"

chmod -R g+rwX results/jishan results/jishan_smoke 2>/dev/null || true
