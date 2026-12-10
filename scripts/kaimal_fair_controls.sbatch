#!/bin/bash
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=fair_controls_kaimal
#SBATCH --output=results/kaimal/fair_controls_slurm-%j.out

# Fairness controls for RoBERTa vs Qwen-LoRA at equal target data.
#  A: RoBERTa from plain roberta-base (no CoNLL stage), Usman's exact few-shot settings.
#  B: Qwen LoRA with a CoNLL stage (2,000 sentences, 1 epoch) before the same FIN subsets.
module purge
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24
export TMPDIR=/scratch1/kaimal/tmp
mkdir -p "$TMPDIR" results/kaimal/roberta_noinit results/kaimal/qwen_lora
nvidia-smi | head -n 12

# A. RoBERTa without news pretraining (group HF cache from setup.sh). Subsets are rebuilt
#    with the same deterministic shuffle; the cmp lines prove they match Usman's files.
python src/fewshot_usman.py --domain fin --budgets 10 25 100 --init roberta-base \
    --out-root results/kaimal/roberta_noinit
python src/fewshot_usman.py --domain bc5cdr --budgets 10 --init roberta-base \
    --out-root results/kaimal/roberta_noinit
for f in results/kaimal/roberta_noinit/subsets/*.jsonl; do
    cmp "$f" "results/usman/subsets/$(basename $f)" && echo "same subset: $(basename $f)"
done

# B. Qwen LoRA with a CoNLL stage first (weights already in my scratch cache).
export HF_HOME=/scratch1/kaimal/hf_cache HF_HUB_OFFLINE=1
REV=b968826d9c46dd6066d109eabc6255188de91218
set -e   # smoke test: tiny CoNLL stage + 20 test sentences
python src/qwen_lora_kaimal.py --domain fin --k 10 --seed 42 --source-n 40 --n 20 --revision $REV \
    --out-root results/kaimal/qwen_lora_smoke
set +e
lora() { python src/qwen_lora_kaimal.py --domain fin --k $1 --seed $2 --source-n 2000 --revision $REV; }
for s in 42 43 44; do lora 10 $s; done
for s in 42 43 44; do lora 25 $s; done
lora 100 42
