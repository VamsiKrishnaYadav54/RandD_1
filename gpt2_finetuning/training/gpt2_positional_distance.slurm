#!/bin/bash
#SBATCH --job-name=pos-dis
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --qos=a40
#SBATCH --mem=8G
#SBATCH -o outputs/runs/gpt2/pos_dist.%j.out
#SBATCH -e outputs/runs/gpt2/pos_dist.%j.err

# Activate environment
source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

# Offline flags (no internet on compute nodes)
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false


python training/gpt2_positional_distance.py \
  outputs/runs/checkpoints/gpt2/checkpoint-117000 \
  cosine \
  512



