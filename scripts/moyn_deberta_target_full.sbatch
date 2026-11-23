#!/bin/bash
#SBATCH --job-name=deberta_target_full
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/moyn_%x_%j.out

# Full-target DeBERTa-v3: train directly on each target domain's full training set,
# test in-domain. Same settings as the RoBERTa run, only the model changes.
# Runs in full fp32 (no fp16), so it is slower than RoBERTa.
# Submit from the group24 root:  sbatch scripts/moyn_deberta_target_full.sbatch
# Other seeds:                   sbatch --export=ALL,SEED=43 scripts/moyn_deberta_target_full.sbatch
# Debug test:                    sbatch --partition=debug --gres=gpu:1 --time=00:30:00 --export=ALL,LIMIT=200 scripts/moyn_deberta_target_full.sbatch

set -euo pipefail
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24

SEED=${SEED:-42}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}   # empty unless LIMIT is set
EPOCHS=${LIMIT:+1}                   # 1 epoch for debug, otherwise 5 like RoBERTa
EPOCHS=${EPOCHS:-5}

for DOMAIN in bc5cdr fin; do
  python -m src.training.train \
    --model microsoft/deberta-v3-base \
    --train data/processed/${DOMAIN}/train.jsonl \
    --val   data/processed/${DOMAIN}/validation.jsonl \
    --test  data/processed/${DOMAIN}/test.jsonl \
    --epochs ${EPOCHS} \
    --out   results/moyn/deberta_${DOMAIN}_targetfull_full_${SEED}${LIMIT:+_debug} \
    --seed  ${SEED} \
    ${LIMIT_ARG}
done

chmod -R g+rwX results/moyn
