#!/bin/bash
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --exclude=d14-16
#SBATCH --job-name=fewshot_usman
#SBATCH --output=results/usman/slurm-%j.out

source /project2/xiangren_1987/group24/setup.sh
cd /project2/xiangren_1987/group24
python src/fewshot_usman.py --domain bc5cdr
python src/fewshot_usman.py --domain fin
python src/fix_bio_usman.py
