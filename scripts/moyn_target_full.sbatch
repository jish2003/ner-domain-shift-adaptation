#!/bin/bash
#SBATCH --job-name=target_full
#SBATCH --account=xiangren_1987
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
OUT_ROOT=${OUT_ROOT:-results/moyn}
EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
  EXTRA_ARGS=(--limit "$LIMIT")
fi

for DOMAIN in bc5cdr fin; do
  python -m src.training.train \
    --train data/processed/${DOMAIN}/train.jsonl \
    --val   data/processed/${DOMAIN}/validation.jsonl \
    --test  data/processed/${DOMAIN}/test.jsonl \
    --epochs "${EPOCHS:-5}" \
    --out   "${OUT_ROOT}/${DOMAIN}_targetfull_full_${SEED}" \
    --seed  "${SEED}" "${EXTRA_ARGS[@]}"
  chmod -R g+rwX "${OUT_ROOT}/${DOMAIN}_targetfull_full_${SEED}"
done
