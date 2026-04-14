#!/bin/bash
#SBATCH --job-name=eval-gpt2-2L
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --qos=a40
#SBATCH --mem=16G
#SBATCH -o outputs/runs/2layer/eval_gpt2_2L.%j.out
#SBATCH -e outputs/runs/2layer/eval_gpt2_2L.%j.err

source /lustre-flash/apps/spack/share/spack/setup-env.sh
source ~/miniconda3/bin/activate RandD1

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Evaluate best 2-layer checkpoint (as per trainer_state.json)
python training/eval_gpt2_2layer.py outputs/runs/gpt2-2L/checkpoint-34000 data/test.jsonl

