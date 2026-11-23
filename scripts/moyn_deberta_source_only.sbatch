#!/bin/bash
#SBATCH --job-name=deberta_source_only
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/moyn_%x_%j.out

# Source-only DeBERTa-v3: train on CoNLL-2003 (news), then predict on all three
# test sets. Same settings as the RoBERTa run, only the model changes.
# Runs in full fp32 (no fp16), so it is slower than RoBERTa.
# Submit from the group24 root:  sbatch scripts/moyn_deberta_source_only.sbatch
# Other seeds:                   sbatch --export=ALL,SEED=43 scripts/moyn_deberta_source_only.sbatch
# Debug test:                    sbatch --partition=debug --gres=gpu:1 --time=00:30:00 --export=ALL,LIMIT=200 scripts/moyn_deberta_source_only.sbatch

set -euo pipefail
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24

SEED=${SEED:-42}
LIMIT_ARG=${LIMIT:+--limit $LIMIT --epochs 1}   # empty unless LIMIT is set
OUT=results/moyn/deberta_news_sourceonly_full_${SEED}${LIMIT:+_debug}

python -m src.training.train \
  --model microsoft/deberta-v3-base \
  --train data/processed/conll2003/train.jsonl \
  --val   data/processed/conll2003/validation.jsonl \
  --test  data/processed/conll2003/test.jsonl \
          data/processed/bc5cdr/test.jsonl \
          data/processed/fin/test.jsonl \
  --out   ${OUT} \
  --seed  ${SEED} \
  ${LIMIT_ARG}

chmod -R g+rwX results/moyn
