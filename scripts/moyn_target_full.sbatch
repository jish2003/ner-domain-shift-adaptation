#!/bin/bash
#SBATCH --job-name=target_full
#SBATCH --account=REPLACE_WITH_MYACCOUNT_ID
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/moyn_%x_%j.out

# Full-target baselines (the "ceiling" that gap recovery is measured against):
# train RoBERTa directly on each target domain's full training set, test in-domain.
# Submit from the group24 root:  sbatch scripts/moyn_target_full.sbatch

set -euo pipefail
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24

SEED=${SEED:-42}

for DOMAIN in bc5cdr fin; do
  python -m src.training.train \
    --train data/processed/${DOMAIN}/train.jsonl \
    --val   data/processed/${DOMAIN}/validation.jsonl \
    --test  data/processed/${DOMAIN}/test.jsonl \
    --epochs 5 \
    --out   results/moyn/${DOMAIN}_targetfull_full_${SEED} \
    --seed  ${SEED}
done

chmod -R g+rwX results/moyn
