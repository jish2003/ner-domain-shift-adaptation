#!/bin/bash
#SBATCH --job-name=gliner_main
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/moyn_%x_%j.out

# GLiNER (Task 4): zero-shot and full-target runs for both target domains.
# Submit from the group24 root:  sbatch scripts/moyn_gliner_main.sbatch
# Debug test (50 sentences per file):
#   sbatch --partition=debug --gres=gpu:1 --time=00:30:00 --export=ALL,LIMIT=50 scripts/moyn_gliner_main.sbatch

set -euo pipefail
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24

# use the model already downloaded on the login node, compute nodes stay offline
export HF_HOME=/project2/xiangren_1987/group24/hf_cache
export HF_HUB_OFFLINE=1

SEED=${SEED:-42}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}   # empty unless LIMIT is set
OUT=results/moyn/gliner${LIMIT:+_debug}

for DOMAIN in fin bc5cdr; do
  # zero-shot, threshold tuned on validation
  python src/gliner_moyn.py --mode zeroshot --tune-threshold \
    --val  data/processed/${DOMAIN}/validation.jsonl \
    --test data/processed/${DOMAIN}/test.jsonl \
    --out  ${OUT}/zeroshot_${DOMAIN} \
    ${LIMIT_ARG}

  # full-target: fine-tune on the whole training set
  python src/gliner_moyn.py --mode full --seed ${SEED} \
    --train data/processed/${DOMAIN}/train.jsonl \
    --test  data/processed/${DOMAIN}/test.jsonl \
    --out   ${OUT}/full_${DOMAIN}_${SEED} \
    ${LIMIT_ARG}
done

chmod -R g+rwX results/moyn
