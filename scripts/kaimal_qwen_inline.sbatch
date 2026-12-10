#!/bin/bash
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --job-name=qwen_inline_kaimal
#SBATCH --output=results/kaimal/qwen_inline/slurm-%j.out

# Qwen3-8B with GPT-NER-style inline output (@@entity##). Same model revision,
# test rows, demonstrations and guideline as Task 3; only the output format changes.
module purge
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24
export HF_HOME=/scratch1/kaimal/hf_cache          # weights go to my scratch, not /project2
export TMPDIR=/scratch1/kaimal/tmp
mkdir -p "$HF_HOME" "$TMPDIR" results/kaimal/qwen_inline
nvidia-smi | head -n 12
REV=b968826d9c46dd6066d109eabc6255188de91218

# 1. Download the pinned model revision once (~16 GB).
set -e
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-8B', revision='$REV'))"
export HF_HUB_OFFLINE=1

# 2. Smoke test: 20 FIN sentences in a separate folder; abort if it fails.
python src/qwen_inline_kaimal.py --domain fin --kind zeroshot --n 20 --revision $REV \
    --out-root results/kaimal/qwen_inline_smoke
set +e

run() { python src/qwen_inline_kaimal.py --domain $1 --kind $2 --seed $3 --batch-size $4 --revision $REV; }

# 3. Real runs, FIN first (needed for tomorrow), then BC5CDR. One failure does not stop the rest.
run fin zeroshot 42 16
for s in 42 43 44; do run fin demos10 $s 8; done
run fin guideline 42 16
run bc5cdr zeroshot 42 16
for s in 42 43 44; do run bc5cdr demos10 $s 8; done
run bc5cdr guideline 42 16
