#!/bin/bash
#SBATCH --job-name=jishan_sel
#SBATCH --account=xiangren_1987
#SBATCH --partition=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:55:00
#SBATCH --output=logs/jishan_%x_%j.out
set -uo pipefail
STRATEGY=${STRATEGY:?set STRATEGY with --export=ALL,STRATEGY=diverse or uncertainty}
BUDGETS=${BUDGETS:-"10 50 200"}
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24
echo "strategy=$STRATEGY budgets=$BUDGETS"
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 5 > logs/jishan_${STRATEGY}_gpumem.csv &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
for d in bc5cdr fin; do
  echo "=== generate subsets: $STRATEGY $d ==="
  python src/selection_jishan.py --domain $d --strategy $STRATEGY --budgets 10 25 50 100 200 --seeds 42 43 44
done
for d in bc5cdr fin; do
  echo "=== train: $STRATEGY $d budgets $BUDGETS ==="
  python src/run_selection_jishan.py --domain $d --strategy $STRATEGY --budgets $BUDGETS --seeds 42 43 44
done
chmod -R g+rwX results/jishan 2>/dev/null || true
