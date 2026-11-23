#!/bin/bash
#SBATCH --job-name=gliner_fewshot
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-29
#SBATCH --output=logs/moyn_%x_%A_%a.out

# GLiNER (Task 4): few-shot fine-tuning on the same subset files as RoBERTa.
# 30 array tasks = 2 domains x budgets 10/25/50/100/200 x seeds 42-44.
# Submit from the group24 root:  sbatch scripts/moyn_gliner_fewshot.sbatch
# Debug test (first 2 runs, 50 test sentences each):
#   sbatch --partition=debug --gres=gpu:1 --time=00:30:00 --array=0-1 --export=ALL,LIMIT=50 scripts/moyn_gliner_fewshot.sbatch

set -euo pipefail
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24

# use the model already downloaded on the login node, compute nodes stay offline
export HF_HOME=/project2/xiangren_1987/group24/hf_cache
export HF_HUB_OFFLINE=1

LIMIT_ARG=${LIMIT:+--limit $LIMIT}   # empty unless LIMIT is set
OUT=results/moyn/gliner${LIMIT:+_debug}

# sorted list of subset files, so each array index always means the same run
FILES=($(ls results/usman/subsets/*_train_*_4[234].jsonl | sort))
FILE=${FILES[$SLURM_ARRAY_TASK_ID]}
NAME=$(basename ${FILE} .jsonl)    # e.g. bc5cdr_train_10_42
DOMAIN=${NAME%%_train_*}           # e.g. bc5cdr
SEED=${NAME##*_}                   # e.g. 42

echo "run ${SLURM_ARRAY_TASK_ID}: ${NAME}"

python src/gliner_moyn.py --mode fewshot --seed ${SEED} \
  --train ${FILE} \
  --test  data/processed/${DOMAIN}/test.jsonl \
  --out   ${OUT}/${NAME/_train/} \
  ${LIMIT_ARG}

chmod -R g+rwX results/moyn
