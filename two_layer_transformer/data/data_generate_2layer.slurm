#!/bin/bash
#SBATCH --job-name=data-generate
#SBATCH --output=data/output.txt
#SBATCH --error=data/error.txt
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --qos=a40

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

python data/data_generate_2layer.py --n 262144 --min_len 1 --max_len 500 --seed 20251015 --train 0.90 --val 0.05 --test 0.05
