#!/bin/bash
#SBATCH --job-name=jishan_b1
#SBATCH --account=xiangren_1987
#SBATCH --partition=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:55:00
#SBATCH --output=logs/jishan_%x_%j.out
set -uo pipefail
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 5 > logs/jishan_b1_gpumem.csv &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
echo "=== smoke: uncertainty ==="
python src/selection_jishan.py --domain bc5cdr --strategy uncertainty --limit 300 --budgets 10 --seeds 42 --out-root results/jishan_smoke || echo "SMOKE_UNCERTAINTY_FAILED"
echo "=== smoke: diverse (model embeddings) ==="
python src/selection_jishan.py --domain bc5cdr --strategy diverse --limit 300 --budgets 10 --seeds 42 --out-root results/jishan_smoke || echo "SMOKE_DIVERSE_FAILED"
echo "=== repro: random 10-shot bc5cdr seed 42 with current train.py ==="
python -m src.training.train --train results/usman/subsets/bc5cdr_train_10_42.jsonl --val data/processed/bc5cdr/validation.jsonl --test data/processed/bc5cdr/test.jsonl --out results/jishan/repro/bc5cdr_random_10_42 --init results/moyn/news_sourceonly_full_42/model --max-steps 200 --lr 5e-5 --batch-size 16 --seed 42
python - <<'PY'
import json
old=json.load(open("results/usman/bc5cdr_fewshot_10_42/metrics.json"))["test"]["bc5cdr_test"]["f1"]
new=json.load(open("results/jishan/repro/bc5cdr_random_10_42/metrics.json"))["test"]["bc5cdr_test"]["f1"]
print("REPRO old_f1=%.4f new_f1=%.4f diff=%.4f" % (old, new, new-old))
PY
rm -rf results/jishan/repro/bc5cdr_random_10_42/model
for d in bc5cdr fin; do
  echo "=== entity_rich $d budgets 10 50 200 seeds 42 43 44 ==="
  python src/run_selection_jishan.py --domain $d --strategy entity_rich --budgets 10 50 200 --seeds 42 43 44
done
chmod -R g+rwX results/jishan results/jishan_smoke 2>/dev/null || true
