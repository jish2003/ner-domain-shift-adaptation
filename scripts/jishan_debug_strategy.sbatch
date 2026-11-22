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
STRATEGY=${STRATEGY:?set STRATEGY=diverse or uncertainty or entity_rich in the environment}
BUDGETS=${BUDGETS:-"10 50 200"}
MINLEN=${MINLEN:-0}
if [ "$MINLEN" -gt 0 ]; then NAME=${STRATEGY}_len${MINLEN}; else NAME=$STRATEGY; fi
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24
echo "strategy=$STRATEGY name=$NAME minlen=$MINLEN budgets=$BUDGETS"
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 5 > logs/jishan_${NAME}_gpumem.csv &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
for d in bc5cdr fin; do
  echo "=== generate subsets: $NAME $d ==="
  python src/selection_jishan.py --domain $d --strategy $STRATEGY --min-len $MINLEN --budgets 10 25 50 100 200 --seeds 42 43 44
done
for d in bc5cdr fin; do
  echo "=== train: $NAME $d budgets $BUDGETS ==="
  python src/run_selection_jishan.py --domain $d --strategy $NAME --budgets $BUDGETS --seeds 42 43 44
done
chmod -R g+rwX results/jishan 2>/dev/null || true
