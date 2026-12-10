#!/bin/bash
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --job-name=qwen_lora_kaimal
#SBATCH --output=results/kaimal/qwen_lora/slurm-%j.out

# Professor feedback: (1) Qwen LoRA fine-tuning; peer feedback: (4) guideline held-out role words.
module purge
source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24
export HF_HOME=/scratch1/kaimal/hf_cache HF_HUB_OFFLINE=1   # weights already downloaded
export TMPDIR=/scratch1/kaimal/tmp
mkdir -p "$TMPDIR" results/kaimal/qwen_lora
nvidia-smi | head -n 12
REV=b968826d9c46dd6066d109eabc6255188de91218

# Smoke test: LoRA on 10 FIN sentences, decode 20; abort the job if it crashes.
set -e
python src/qwen_lora_kaimal.py --domain fin --k 10 --seed 42 --n 20 --revision $REV \
    --out-root results/kaimal/qwen_lora_smoke
set +e

# Item 4: guideline held-out role words (FIN, ~3 min each). 'full' must reproduce Task 3's 45.7.
for v in full no_lender no_borrower no_examples; do
    python src/qwen_guideline_holdout_kaimal.py --variant $v --revision $REV
done

# Item 1: LoRA. FIN first (k=10 x3 seeds, k=25 x3, k=100 x1), then BC5CDR k=10 x3.
lora() { python src/qwen_lora_kaimal.py --domain $1 --k $2 --seed $3 --revision $REV; }
for s in 42 43 44; do lora fin 10 $s; done
for s in 42 43 44; do lora fin 25 $s; done
lora fin 100 42
for s in 42 43 44; do lora bc5cdr 10 $s; done
