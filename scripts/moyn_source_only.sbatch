#!/bin/bash
#SBATCH --job-name=source_only
#SBATCH --account=REPLACE_WITH_MYACCOUNT_ID
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/moyn_%x_%j.out

# Source-only baseline: train RoBERTa on CoNLL-2003 (news), then predict on
# all three test sets: CoNLL (in-domain), BC5CDR (biomedical), fin (financial).
# Submit from the group24 root:  sbatch scripts/moyn_source_only.sbatch

set -euo pipefail
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24

SEED=${SEED:-42}

python -m src.training.train \
  --train data/processed/conll2003/train.jsonl \
  --val   data/processed/conll2003/validation.jsonl \
  --test  data/processed/conll2003/test.jsonl \
          data/processed/bc5cdr/test.jsonl \
          data/processed/fin/test.jsonl \
  --out   results/moyn/news_sourceonly_full_${SEED} \
  --seed  ${SEED}

chmod -R g+rwX results/moyn
