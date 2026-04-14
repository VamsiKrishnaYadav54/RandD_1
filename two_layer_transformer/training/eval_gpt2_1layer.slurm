#!/bin/bash
#SBATCH --job-name=eval-gpt2-1L
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --qos=a40
#SBATCH --mem=16G
#SBATCH -o outputs/runs/1layer/eval_gpt2_1L.%j.out
#SBATCH -e outputs/runs/1layer/eval_gpt2_1L.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Evaluate best 2-layer checkpoint (as per trainer_state.json)
python training/eval_gpt2_1layer.py outputs/runs/gpt2-1L/checkpoint-69000 data/test.jsonl

